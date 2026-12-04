"""Repeat frozen cube training recipes with the new reference as a paired arm."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'artifacts/orca_benchmark_suite'
CYLINDER = ROOT / 'artifacts/orca_cylinder_s02'
RAW_CYLINDER = ROOT / 'artifacts/orca_cylinder_raw_video_20261009'
TRANSFER_CYLINDER = ROOT / 'artifacts/orca_cylinder_study'
RUNNER = SUITE / 'S17/F01_registered/reproduction/python_cpu'
TRAINER = ROOT / 'scripts/train_s19_cube.py'


def recipes(suite, seeds):
    if suite == 'S03':
        protocol = json.loads((SUITE/'S03/confirmation_protocol.json').read_text())
        methods = dict(ppo_fixed=('pure_fixed', 'pure'), ppo_tuned=('pure', 'pure'), guided_tuned=('guided', 'guided'),
                       residual_tuned=('original', 'residual'))
        for old in protocol['training_jobs']:
            if old['seed'] not in seeds or old['group'] not in methods:
                continue
            name, method = methods[old['group']]
            yield name, dict(old, method=method)
            if name == 'original':
                yield 'recovery_R1', dict(old, method=method)
    elif suite in ('S07', 'S08'):
        folder = SUITE/suite
        protocol = json.loads((folder/'protocol.json').read_text())
        dataset = (SUITE/'S06/D03_implicit_demonstrations/trajectories.npz' if suite == 'S07'
                   else folder/'demonstrations/trajectories.npz')
        for seed in seeds:
            if seed not in protocol['training_seeds']:
                raise ValueError(f'Unregistered {suite} seed {seed}')
            for old in protocol['methods']:
                name = {'ppo': 'pure', 'residual': 'original'}.get(old, old)
                method = 'residual' if name == 'original' else name
                job = dict(task=suite, method=method, seed=seed, steps=protocol['steps'],
                           interval=protocol['steps']//(protocol['evals']-1), eval_start=protocol['dev_seeds'][0],
                           eval_count=len(protocol['dev_seeds']), std=.1, learning_rate=protocol['learning_rate'],
                           shaping=1., height_weight=5., model=folder/'inputs/model.xml',
                           reference=folder/'inputs/reference.npz')
                if method == 'guided':
                    job.update(dataset=dataset, bc_updates=protocol['bc_updates'])
                yield name, job
                if name == 'original':
                    yield 'recovery_R1', job
    elif suite in ('cylinder_raw', 'cylinder_transfer'):
        origin = RAW_CYLINDER if suite == 'cylinder_raw' else TRANSFER_CYLINDER
        protocol = json.loads((origin/'protocol.json').read_text())
        hashes = protocol['frozen_sha256'] if suite == 'cylinder_raw' else protocol['job_sha256']
        for filename in protocol['train_jobs']:
            path = ROOT/filename
            data = path.read_bytes()
            if sha256(data).hexdigest() != hashes[filename]:
                raise ValueError(f'Archived job has changed: {path}')
            old = json.loads(data)
            if old['seed'] not in seeds:
                continue
            name = {'ppo': 'pure', 'residual': 'original'}.get(old['method'], old['method'])
            method = 'residual' if name == 'original' else name
            job = dict(old, task=suite, method=method, shaping=old.get('shaping', 1.),
                       interval=old['steps']//(old.get('evals', 5)-1), bc_updates=protocol['bc_updates'])
            yield name, job
            if name == 'original':
                yield 'recovery_R1', job
    else:
        path = CYLINDER/'protocol.json' if suite == 'cylinder_s02' else SUITE/'S02/protocol.json'
        protocol = json.loads(path.read_text())
        for seed in seeds:
            if seed not in protocol['train_seeds']:
                raise ValueError(f'Unregistered S02 seed {seed}')
            for old, settings in protocol['recipes'].items():
                name = {'ppo': 'pure', 'residual': 'original'}.get(old, old)
                method = name if name in ('pure', 'guided') else 'residual'
                job = dict(settings, seed=seed, steps=protocol['training_steps'], method=method,
                           eval_start=protocol['dev_seeds'][0], eval_count=len(protocol['dev_seeds']),
                           shaping=1., variant=old if old in ('linear', 'unrefined') else 'video')
                yield name, job
                if name == 'original':
                    yield 'recovery_R1', job


def execute(args, method_name, recipe):
    seed = recipe['seed']
    output = args.output / f's{seed}' / method_name
    if (output/'summary.json').is_file():
        saved = json.loads((output/'summary.json').read_text())
        if saved['status'] == 'completed' and saved['final_step'] == recipe['steps']:
            return method_name, seed, 'existing'
    existing = output/'run_config.json'
    resumable = existing.is_file() and 'resume_recipe' in json.loads(existing.read_text())
    if output.exists() and not resumable:
        if not args.retry_interrupted:
            raise FileExistsError(f'Incomplete attempt already exists: {output}')
        archived = output.with_name(f'{output.name}.interrupted.{time.time_ns()}')
        output.rename(archived)
        if output.with_suffix('.log').exists():
            output.with_suffix('.log').rename(archived.with_name(archived.name+'.log'))
        print('PRESERVED', archived, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(RUNNER), str(TRAINER), '--output', str(output),
               '--checkpoint-interval', str(recipe.get('interval', 40960))]
    for key in ('seed', 'steps', 'eval_start', 'eval_count', 'std', 'learning_rate', 'shaping', 'method'):
        command.extend(('--'+key.replace('_', '-'), str(recipe[key])))
    if recipe.get('variant', 'video') != 'video':
        command.extend(('--variant', recipe['variant']))
    if args.suite == 'cylinder_s02':
        source = CYLINDER/'inputs'
        command.extend(('--task', 'cylinder_s02', '--model', str(source/'model.xml')))
        if method_name != 'recovery_R1':
            command.extend(('--reference', str(source/'reference.npz')))
        if method_name == 'guided':
            command.extend(('--dataset', str(source/'demos/trajectories.npz')))
        if method_name == 'unrefined':
            command.extend(('--raw-reference', str(source/'unrefined.npz')))
    if 'task' in recipe:
        for key in ('task', 'model', 'height_weight', 'dataset', 'bc_updates'):
            if key in recipe:
                command.extend(('--'+key.replace('_', '-'), str(recipe[key])))
        if method_name != 'recovery_R1':
            command.extend(('--reference', str(recipe['reference'])))
    if method_name == 'recovery_R1':
        command.extend(('--reference', str(args.reference)))
    if resumable:
        command.append('--resume')
    try:
        with output.with_suffix('.log').open('a' if resumable else 'x') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f'{method_name} seed {seed} exited {error.returncode}. Log: {log.name}') from error
    return method_name, seed, 'finished'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('S02', 'S03', 'S07', 'S08', 'cylinder_s02', 'cylinder_raw',
                                            'cylinder_transfer'),
                        required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', choices=('pure_fixed', 'pure', 'guided', 'original',
                                                    'linear', 'unrefined', 'recovery_R1'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--retry-interrupted', action='store_true',
                        help='Preserve older partial runs and restart those without full PPO state')
    args = parser.parse_args()
    args.reference, args.output = args.reference.resolve(), args.output.resolve()
    if not args.reference.is_file() or len(set(args.seeds)) != len(args.seeds) or args.workers < 1:
        parser.error('Need an existing learned reference, distinct seeds and positive concurrency.')
    registered = [(name, job) for name, job in recipes(args.suite, args.seeds)
                  if args.arms is None or name in args.arms]
    if {job['seed'] for _, job in registered} != set(args.seeds):
        parser.error('Seed selection does not match the frozen experiment protocol.')
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(execute, args, name, job): (name, job['seed']) for name, job in registered}
        for job in as_completed(tasks):
            try:
                print(*job.result(), flush=True)
            except (RuntimeError, FileExistsError) as error:
                failed.append(tasks[job])
                print(str(error), flush=True)
    if failed:
        raise RuntimeError(f'Incomplete matrix entries {failed}')


if __name__ == '__main__':
    main()
