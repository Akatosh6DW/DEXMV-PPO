"""Replay the 36 mm Orca guidance studies with a recovery-ranked reference arm."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
PLAYGROUND = ROOT / 'Aero-Hand/sim_rl/mujoco_playground'
TRAINER = ROOT / 'scripts/train_orca_guidance_recheck.py'
SOURCE = ARTIFACTS / 'orca30/dexmv_slow_acquisition_o21/reference.npz'
MODEL = ARTIFACTS / 'orca_residual/models/cube.xml'
DATASET = ARTIFACTS / 'orca_residual/shared_cube_demos/trajectories.npz'
GUIDANCE = ARTIFACTS / 'orca_guidance_recheck'
LONG = ARTIFACTS / 'orca_guidance_long'
SUITES = {'P01': (GUIDANCE/'P01_pilot', ()),
          'C01': (GUIDANCE/'C01_confirmatory', (GUIDANCE/'E01_heldout',)),
          'L01': (LONG/'L01_train', (LONG/'T01_nominal', LONG/'T02_offset'))}
ARM_ORDER = ('recovery', 'residual', 'bc', 'pure')
PPO_SETTINGS = dict(num_envs=128, batch_size=128, num_minibatches=4, unroll_length=20,
                    num_updates_per_batch=4, discounting=.99, entropy_cost=.001,
                    demo_loss_weight=0, stochastic=False)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value, freeze=False):
    if freeze and path.exists():
        if read(path) != value:
            raise ValueError(f'Inputs changed since {path} was frozen')
        return
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def evaluate_steps(protocol):
    interval = protocol['steps'] // (protocol['evals'] - 1)
    steps = list(range(0, protocol['steps']+1, interval))
    if len(steps) != protocol['evals'] or steps[-1] != protocol['steps']:
        raise ValueError('Historical PPO evaluation grid is not exact')
    return steps


def read_steps(path):
    with path.open() as file:
        return [int(row['step']) for row in csv.DictReader(file)]


def audit(name):
    root, heldout_paths = SUITES[name]
    protocol = read(root/'protocol.json')
    records = [json.loads(line) for line in (root/'iterations.jsonl').read_text().splitlines()]
    expected = set()
    for reward, arm, seed in product(protocol['rewards'], protocol['arms'], protocol['seeds']):
        for std in [protocol['chosen'][arm]['std']] if protocol['chosen'] else protocol['stds']:
            expected.add((reward, arm, seed, std))
    frozen = {key: protocol[key] for key in ('steps', 'evals', 'eval_start', 'eval_count')}
    file_hashes = {f'{key}_sha256': digest(path) for key, path in
                   (('reference', SOURCE), ('dataset', DATASET), ('model', MODEL))}
    steps = evaluate_steps(protocol)
    jobs = []
    seen = set()
    for record in records:
        location = root/record['run']
        config = read(location/'run_config.json')
        job = (config['reward'], config['arm'], config['seed'], config['init_std'])
        if (record['returncode'] != 0 or job in seen or job not in expected or
                any(config[key] != value for key, value in (frozen | file_hashes | PPO_SETTINGS).items()) or
                read_steps(location/'metrics.csv') != steps):
            raise ValueError(f'Historical training provenance mismatch at {location}')
        seen.add(job)
        if any(not (location/f'step_{step:09d}'/'params.pkl').is_file() for step in steps):
            raise ValueError(f'Missing historical PPO weights at {location}')
        jobs.append(dict(name=location.name, archive=str(location),
                         **{key: config[key] for key in ('reward', 'arm', 'seed', 'init_std',
                                                        'learning_rate')}, **frozen))
    if seen != expected:
        raise ValueError(f'Missing historical training conditions in {name}')

    panels = {}
    for path in heldout_paths:
        panel = read(path/'protocol.json')
        if panel['protocol_sha256'] != digest(root/'protocol.json'):
            raise ValueError(f'Held-out protocol does not belong to {name}')
        points = panel['checkpoints'] if isinstance(panel['checkpoints'], dict) else {
            'initial': 0, 'terminal': protocol['steps']}
        for job, (label, step) in product(jobs, points.items()):
            folder = path/f"{job['name']}_{label}"
            evidence = read(folder/'summary.json')
            cases = read(folder/'episodes.json')
            weight = root/job['name']/f'step_{step:09d}'/'params.pkl'
            if (digest(weight) != evidence['checkpoint_sha256'] or evidence['checkpoint_step'] != step
                    or cases['seeds'] != panel['seeds'] or len(cases['success30']) != len(panel['seeds'])):
                raise ValueError(f'Held-out evidence mismatch at {folder}')
        panels[path.name] = dict(archive=str(path), seeds=panel['seeds'],
                                 jitter=panel.get('jitter', .002), points=points)
    mapped = [dict(job, name=job['name'].replace('_residual_', '_recovery_'), arm='recovery')
              for job in jobs if job['arm'] == 'residual']
    jobs = mapped + sorted(jobs, key=lambda job: ARM_ORDER.index(job['arm']))
    return dict(archive=str(root), protocol_sha256=digest(root/'protocol.json'),
                original_jobs=len(seen), added_recovery_jobs=len(mapped),
                test_panels=panels, jobs=jobs, **frozen)


def train(job, output, reference, native_config, backend):
    path = output/job['name']
    if not (path/'summary.json').is_file():
        options = {key: job[key] for key in ('reward', 'seed', 'init_std', 'learning_rate',
                                             'steps', 'evals', 'eval_start', 'eval_count')}
        options.update(arm='residual' if job['arm'] == 'recovery' else job['arm'],
                       output=path, reference=reference)
        command = [sys.executable, '-u', str(TRAINER), '--compact']
        command.extend(f'--{key.replace("_", "-")}={value}' for key, value in options.items())
        if (path/'run_config.json').exists():
            command.append('--resume')
        elif path.exists():
            path.rename(path.with_name(f'{path.name}.before_manifest.{time.time_ns()}'))
        with (output/f"{job['name']}.log").open('a') as log:
            print('TRAIN', job['name'], job['steps'], flush=True)
            subprocess.run(command, env=dict(os.environ, PYTHONPATH=str(PLAYGROUND)),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    config = read(path/'run_config.json')
    steps = evaluate_steps(job)
    if (read_steps(path/'metrics.csv') != steps or read(path/'env_config.json') != native_config
            or config['reference_sha256'] != digest(reference)
            or config['backend'] != backend
            or any(config[key] != job[key] for key in ('reward', 'seed', 'init_std', 'learning_rate'))
            or any(config[key] != value for key, value in PPO_SETTINGS.items())):
        raise ValueError(f'Replay changed the native training settings at {path}')
    return path


def summarize(suite, output):
    import numpy as np

    jobs = suite['jobs']
    curve = {}
    resets = {}
    for job in jobs:
        path = output/job['name']
        steps = evaluate_steps(job)
        for step in steps:
            case = path/f'step_{step:09d}'
            with np.load(case/'trajectories.npz', allow_pickle=False) as trace:
                qpos = trace['initial_qpos']
                np.testing.assert_array_equal(qpos, resets.setdefault('development', qpos))
                episodes = read(case/'episodes.json')
                from s19_guidance_scoring import check_trace
                check_trace(trace, episodes)
        curve[job['name']] = read(path/'summary.json')
    differences = []
    by_block = {(job['reward'], job['seed'], job['arm'], job['init_std']): job['name'] for job in jobs}
    for job in jobs:
        if job['arm'] != 'recovery':
            continue
        r = curve[job['name']]
        key = (job['reward'], job['seed'], 'residual', job['init_std'])
        old = curve[by_block[key]]
        comparisons = [dict(control=by_block[key], auc_delta=r['auc']-old['auc'],
                            baseline_step=old['sustained75_step'], recovery_step=r['sustained75_step'],
                            change_above_start_auc=r['gain_auc']-old['gain_auc'])]
        for arm in ('pure', 'bc'):
            for (reward, seed, kind, _), name in by_block.items():
                if (reward, seed, kind) == (job['reward'], job['seed'], arm):
                    old = curve[name]
                    comparisons.append(dict(control=name, auc_delta=r['auc']-old['auc'],
                                            baseline_step=old['sustained75_step'],
                                            recovery_step=r['sustained75_step'],
                                            change_above_start_auc=r['gain_auc']-old['gain_auc']))
        differences.append(dict(recovery=job['name'], comparisons=comparisons))
    save(output/'comparison.json', dict(training=curve, paired_differences=differences,
                                        matched_development_resets=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--suite', choices=tuple(SUITES), nargs='+', default=list(SUITES))
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    suites = {name: audit(name) for name in args.suite}
    root.mkdir(parents=True, exist_ok=True)
    for name, suite in suites.items():
        print('AUDITED', name, suite['original_jobs'], suite['added_recovery_jobs'],
              suite['steps'], suite['evals'], flush=True)
    if args.audit_only:
        save(root/'archival_coverage.json', suites)
        return
    if args.fit is None:
        parser.error('--fit required for training and held-out replay')
    backend = subprocess.check_output([sys.executable, '-c', 'import jax; print(jax.default_backend())'],
                                      text=True).strip()
    if backend != args.backend:
        raise RuntimeError(f'Expected {args.backend}, but JAX is using {backend}')
    mapped = args.fit.resolve()/'recovery_reference.npz'
    fit = read(args.fit/'fit.json')
    if (fit['task'] != 'early_cube' or fit['model_sha256'] != digest(MODEL) or
            fit['source_sha256'] != digest(SOURCE) or fit['methods']['recovery']['ref_sha256'] != digest(mapped)):
        raise ValueError('Recovery reference must be fitted on the historical 36 mm cube')
    save(root/'experiment.json', dict(suites=suites, backend=backend, fit_sha256=digest(args.fit/'fit.json'),
                                      reference_sha256=digest(mapped), trainer_sha256=digest(TRAINER)),
         freeze=True)
    for name, suite in suites.items():
        output = root/name
        output.mkdir(exist_ok=True)
        for job in suite['jobs']:
            archive = Path(job['archive'])
            train(job, output, mapped if job['arm'] == 'recovery' else SOURCE,
                  read(archive/'env_config.json'), backend)
        summarize(suite, output)
        if suite['test_panels']:
            subprocess.run([sys.executable, '-u', str(ROOT/'scripts/s19_guidance_scoring.py'),
                            '--experiment', str(root/'experiment.json'), '--suite', name,
                            '--reference', str(mapped), '--output', str(output)],
                           env=dict(os.environ, PYTHONPATH=str(PLAYGROUND)), check=True)


if __name__ == '__main__':
    main()
