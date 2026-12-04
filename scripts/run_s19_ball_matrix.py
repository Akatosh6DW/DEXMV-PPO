"""Run the original S17 stages and add paired learned-mapping residual arms."""

from argparse import ArgumentParser
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import time


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'artifacts/orca_benchmark_suite/S17/F01_registered'
PYTHON = REFERENCE/'reproduction/python_cpu'
DEFAULT_FIT = REFERENCE.parents[1]/'S19/ball/S17_map_R1/fit.json'


def mapping_aliases(fit):
    payload = fit.read_bytes()
    record = json.loads(payload)
    source = REFERENCE.parent/'inputs/grasp_plan.json'
    source_sha = sha256(source.read_bytes()).hexdigest()
    if record['version'] != 'S19-ball-map-1' or record['source_sha256'] != source_sha:
        raise ValueError('S17 mapping fit does not match the registered grasp plan')
    contexts, aliases = {}, {}
    for material in ('rigid', 'soft'):
        context = f'{material}_s17'
        contexts[material] = {arm: dict(candidate=record['methods'][arm]['by_context'][context],
                                       mapping=record['methods'][arm]['mapping'][context])
                              for arm in ('nominal', 'recovery')}
        if contexts[material]['nominal'] == contexts[material]['recovery']:
            aliases[material] = {'nominal': 'recovery'}
    return dict(fit_sha256=sha256(payload).hexdigest(), source_sha256=source_sha,
                standard_conditions_mapping=contexts, aliases=aliases)


@contextmanager
def lock_output(directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_name(f'.{directory.name}.lock').open('a') as handle:
        flock(handle, LOCK_EX)
        yield handle.fileno()


def replace_option(tokens, name, value):
    index = tokens.index(name)
    tokens[index+1] = str(value)


def run(job, output, recipe, args, lock_fd):
    directory = output/job
    if (directory/'summary.json').is_file():
        final = json.loads((directory/'summary.json').read_text())
        config = json.loads((directory/'config.json').read_text())
        command = recipe['commands']
        if (final['status'] != 'completed' or final['budgets']['steps'] != recipe['steps']
                or config['method'] != recipe['method']
                or config['seed'] != int(command[command.index('--seed')+1])):
            raise ValueError(f'Incompatible existing training result {directory}')
        return
    resume_file = directory/'s19_resume.json'
    resumable = resume_file.is_file()
    if directory.exists() and not resumable:
        if not args.retry_interrupted:
            raise ValueError(f'Incomplete attempt is retained: {directory}')
        archived = directory.with_name(f'{directory.name}.interrupted.{time.time_ns()}')
        directory.rename(archived)
        if directory.with_suffix('.log').exists():
            directory.with_suffix('.log').rename(archived.with_name(archived.name+'.log'))
        print('PRESERVED', archived, flush=True)
    command = list(recipe['commands'])
    replace_option(command, '--output', directory)
    for option in ('--parent', '--init'):
        if option in command:
            prior = Path(command[command.index(option)+1]).relative_to(REFERENCE)
            replace_option(command, option, output/prior)
    command += ['--workers', str(args.workers), '--eval-workers', str(args.eval_workers)]
    if resumable:
        saved = json.loads(resume_file.read_text())
        selected_fit = Path(recipe['commands'][recipe['commands'].index('--fit')+1]) if '--fit' in recipe['commands'] else None
        requested_fit = Path(saved['mapping']['fit']) if saved['mapping']['fit'] else None
        if (selected_fit and requested_fit is None) or (requested_fit and selected_fit is None) or (
                selected_fit and selected_fit.resolve() != requested_fit.resolve()):
            raise ValueError('Existing PPO state uses a different mapped reference')
        command = saved['command'] + ['--resume']
        if requested_fit:
            command += ['--fit', str(requested_fit), '--map-mode', saved['mapping']['mode']]
    directory.parent.mkdir(parents=True, exist_ok=True)
    print('START', job, flush=True)
    with directory.with_suffix('.log').open('a' if resumable else 'x') as log:
        subprocess.run([PYTHON, ROOT/'scripts/train_s19_ball.py', *command], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,), check=True)
    result = json.loads((directory/'summary.json').read_text())
    print('DONE', job, result['metrics']['nominal_delivery'], result['metrics']['single_sustained'], flush=True)


def mapped_parent(tokens, option, name):
    parent = Path(tokens[tokens.index(option)+1])
    previous = parent.parent.parent
    replace_option(tokens, option, previous.with_name(name(previous.name))/parent.parent.name/parent.name)


def expanded(source, fit, modes, repeats, materials, stage, course_maps=()):
    for job, recipe in source.items():
        material, name = job.split('/')
        if material not in materials or not any(f'_s{seed}_' in name for seed in repeats):
            continue
        if stage != 'all' and recipe['stage'] != stage:
            continue
        yield job, recipe
        if name.startswith('residual_'):
            for mode in modes:
                command = list(recipe['commands']) + ['--fit', str(fit), '--map-mode', mode]
                if '--parent' in command:
                    mapped_parent(command, '--parent', lambda previous: previous.replace(
                        'residual_', f'{mode}_', 1))
                yield job.replace('/residual_', f'/{mode}_', 1), dict(recipe, commands=command)
        if recipe['stage'] in ('course', 'matched'):
            for mode in course_maps:
                command = list(recipe['commands'])
                replace_option(command, '--method', 'residual')
                command.remove('--incremental')
                command += ['--map-mode', mode]
                if mode != 'original':
                    command += ['--fit', str(fit)]
                if '--init' in command:
                    mapped_parent(command, '--init', lambda previous: f'{mode}_{previous}')
                yield f'{material}/{mode}_{name}', dict(recipe, method='residual', commands=command)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, choices=(0, 1, 2), nargs='+', default=[0, 1, 2])
    parser.add_argument('--materials', choices=('rigid', 'soft'), nargs='+', default=['rigid','soft'])
    parser.add_argument('--modes', choices=('fixed','nominal','recovery'), nargs='+', default=['nominal','recovery'])
    parser.add_argument('--course-maps', choices=('original', 'nominal', 'recovery'), nargs='+', default=(),
                        help='Add residual arms to the registered three-stage curriculum and open-start control')
    parser.add_argument('--only', choices=('pure', 'bc', 'residual', 'fixed', 'nominal', 'recovery', 'original'), nargs='+',
                        help='Keep only these arms. The specified order applies to base training.')
    parser.add_argument('--stage', choices=('base','adapt','course','matched','all'), default='all')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--eval-workers', type=int, default=3)
    parser.add_argument('--retry-interrupted', action='store_true')
    parser.add_argument('--audit-mappings', action='store_true', help='Verify mapping identity without running physics')
    args = parser.parse_args()
    if min(args.workers, args.eval_workers) < 1 or max(args.workers, args.eval_workers) > 8:
        parser.error('Physics worker counts must be in [1, 8]')
    frozen = (REFERENCE/'protocol.json').read_bytes()
    if sha256(frozen).hexdigest() != (REFERENCE/'protocol.sha256').read_text().strip():
        raise ValueError('The original S17 training manifest has changed')
    if args.audit_mappings:
        record = mapping_aliases(args.fit)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output/'mapping_aliases.json'
        with NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
            stream.write(json.dumps(record, indent=2)+'\n')
        Path(stream.name).replace(path)
        print(' '.join(record['aliases']), flush=True)
        return
    source = json.loads(frozen)['jobs']
    jobs = list(expanded(source, args.fit.resolve(), args.modes, args.repeats, args.materials, args.stage,
                         args.course_maps))
    if args.only:
        def arm(item):
            return item[0].split('/')[1].split('_')[0]

        jobs = [item for item in jobs if arm(item) in args.only]
        if args.stage == 'base':
            jobs.sort(key=lambda item: (args.materials.index(item[0].split('/')[0]), args.only.index(arm(item))))
    if not jobs:
        parser.error('The selected options have no matching registered jobs')
    output = args.output.resolve()
    for job, recipe in jobs:
        with lock_output(output/job) as lock_fd:
            run(job, output, recipe, args, lock_fd)


if __name__ == '__main__':
    main()
