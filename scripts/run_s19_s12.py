"""Reproduce the complete S12 soft-cylinder panel and independent learning curves."""

from argparse import ArgumentParser
from contextlib import contextmanager
from csv import DictReader
from fcntl import LOCK_EX, flock
from hashlib import sha256
from itertools import count
import json
from os import environ
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import time

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import convergence


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT/'artifacts/orca_benchmark_suite'
ARCHIVE = SUITE/'S12/study_v2'
OUTPUT = SUITE/'S19/S12'
STEPS = (0, 10_240, 20_480, 30_720, 40_960, 51_200)
END = STEPS[-1]
SENSITIVITY_THRESHOLDS = (.80, .90, .95)
TRAINED = ('recovery_R1', 'residual', 'guided', 'ppo')
PANEL_BATCH = 8
EVALUATION_PROGRESS = 'evaluation_progress.json'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def verified_cases(directory, seeds):
    rows = read(directory/'episodes.json')
    result = read(directory/'summary.json')
    if (result['status'] != 'completed' or result['count'] != len(seeds)
            or [row['seed'] for row in rows] != seeds):
        raise ValueError(f'S12 suite has missing or unexpected initial states: {directory}')
    for name in ('success15', 'physical_success15'):
        if any(type(row[name]) is not bool for row in rows) or not np.isclose(
                np.mean([row[name] for row in rows]), result[name]):
            raise ValueError(f'Summary differs from scored cases for {name}: {directory}')
    return rows


def frozen_protocol():
    manifest = ARCHIVE/'protocol.json'
    study = read(manifest)
    panel = read(ARCHIVE/'evaluation_plan.json')
    if panel['protocol_sha256'] != digest(manifest) or not panel['sources_verified']:
        raise ValueError('Frozen S12 evaluation plan does not match the original training')
    for name, expected in study['inputs'].items():
        source = ROOT/name
        if source.suffix == '.py':
            source = ARCHIVE/'sources'/source.name
        if digest(source) != expected:
            raise ValueError(f'Historical source has changed: {source}')
    keys = {(j['method'], j['seed']) for j in study['jobs']}
    if keys != {(a, s) for a in TRAINED[1:] for s in study['train_seeds']}:
        raise ValueError('S12 training matrix differs from its archived specification')
    return study, panel


def frozen_evaluation(study, job):
    directory = ROOT/job['output']
    config = read(directory/'evaluation_config.json')
    condition = job['condition']
    seeds = study['conditions'][condition]['seeds']
    info = dict(condition=condition, eval_count=len(seeds), eval_start=seeds[0],
                checkpoint_sha256=job['checkpoint_sha256'])
    if any(config[k] != value for k, value in info.items()) or (job['checkpoint'] and
            digest(ROOT/job['checkpoint']) != config['checkpoint_sha256']):
        raise ValueError(f'Historical evaluation provenance changed: {directory}')
    rows = verified_cases(directory, seeds)
    offsets = []
    for seed in seeds:
        with np.load(directory/f'trajectory_{seed}.npz', allow_pickle=False) as z:
            offsets.append(z['offset'][0].copy())
    return rows, np.asarray(offsets)


def frozen_condition(condition):
    """Load the registered reference anchors for one production replay condition."""
    study, panel = frozen_protocol()
    reference, = [job for job in panel['jobs'] if job['name'] == f'{condition}_reference'
                  and job['condition'] == condition and job['checkpoint'] is None]
    _, offsets = frozen_evaluation(study, reference)
    return study, offsets


def frozen():
    study, panel = frozen_protocol()
    old, anchors = {}, {}
    for job in panel['jobs']:
        condition = job['condition']
        rows, offsets = frozen_evaluation(study, job)
        np.testing.assert_array_equal(anchors.setdefault(condition, offsets), offsets)
        old[job['name']] = dict(strict=sum(e['success15'] for e in rows),
                                physical=sum(e['physical_success15'] for e in rows), count=len(rows))
    if len(old) != 65 or sum(r['count'] for r in old.values()) != 1560:
        raise ValueError('Archived coverage differs from the registered S12 evaluation matrix')
    return study, old, anchors


def mapping():
    fit = OUTPUT/'map_R1/fit.json'
    result = read(fit)
    path = fit.with_name('recovery_reference.npz')
    if (result['task'] != 'S12' or result['model_sha256'] != digest(ARCHIVE/'model.xml')
            or result['methods']['recovery']['sha256'] != digest(path)):
        raise ValueError('The fit does not match the archived S12 model or learned controls')
    costs = {}
    for group in ('train', 'valid'):
        directory = OUTPUT/f'labels_{group}_R1'
        proof = read(directory/'complete.json')
        if (result[f'{group}_labels_sha256'] != digest(directory/'labels.jsonl')
                or proof['source_sha256'] != result['source_sha256']):
            raise ValueError('The frozen R1 label bank changed')
        costs[group] = proof['control_steps']
    return path, dict(fit_sha256=digest(fit), candidates=result['methods']['recovery']['candidate_ids'],
                       control_steps=costs)


CPU_REPLAY_BOOTSTRAP = '''\
import os
from pathlib import Path
import runpy
import sys

from jax._src import xla_bridge

if os.environ.get('JAX_PLATFORMS') != 'cpu':
    raise RuntimeError('The CPU replay bootstrap requires the CPU backend')
xla_bridge.discover_pjrt_plugins = lambda: None
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name='__main__')
'''


def entry(kind, arguments, reference=None, resume=False, *, resumable_evaluation=False, cpu_only=False):
    command = [sys.executable]
    if cpu_only:
        if kind != 'evaluate':
            raise ValueError('The CPU-only bootstrap is for independent replay')
        command.extend(('-c', CPU_REPLAY_BOOTSTRAP))
    command.extend((str(Path(__file__).with_name('s19_s12_entry.py')), '--entry', kind, *arguments))
    if reference:
        command.extend(('--mapped-reference', str(reference)))
    if resume:
        command.append('--resume')
    env = dict(environ, DEXMV_S19_S12_RESUMABLE_EVAL=str(int(resumable_evaluation))) if kind == 'evaluate' else None
    subprocess.run(list(map(str, command)), cwd=ROOT, check=True, env=env)


def keep_partial(path):
    path.rename(path.with_name(f'{path.name}.partial.{time.time_ns()}'))


def wait_memory(minimum):
    if minimum is None:
        return
    for attempt in count():
        with Path('/proc/meminfo').open() as stream:
            available = next(int(line.split()[1]) for line in stream if line.startswith('MemAvailable:'))
        if available >= minimum:
            return
        if attempt % 20 == 0:
            print(f'S12 waiting for memory: {available} < {minimum} KiB', flush=True)
        time.sleep(15)


@contextmanager
def hold_output(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(f'.{output.name}.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        yield


def train(study, arm, seed, workers, mapped, dataset=None, *, minimum_memory=None):
    output = OUTPUT/'training'/f'{arm}_s{seed}'
    with hold_output(output):
        if not (output/'summary.json').is_file():
            wait_memory(minimum_memory)
        return train_arm(study, arm, seed, workers, mapped, output, dataset)


def train_arm(study, arm, seed, workers, mapped, output, dataset):
    source = {'recovery_R1': 'residual', 'guided_replay': 'guided', 'recovery_guided': 'guided'}.get(arm, arm)
    job = next(j for j in study['jobs'] if (j['method'], j['seed']) == (source, seed))
    if (dataset is not None) != (arm in ('guided_replay', 'recovery_guided')):
        raise ValueError('Regenerated S12 guidance arms require their own verified demonstration dataset')
    reference = mapped if arm in ('recovery_R1', 'recovery_guided') else None
    if not (output/'summary.json').is_file():
        flags = list(job['argv'][2:])
        for flag, value in (('--output', output), ('--physics-workers', workers)):
            flags[flags.index(flag)+1] = str(value)
        if dataset is not None:
            flags[flags.index('--dataset')+1] = str(dataset)
        resume = (output/'ppo_state.pkl').exists()
        if output.exists() and not resume:
            keep_partial(output)
        entry('train', flags, reference, resume)
    verify_training(study, job, output, reference, dataset)
    return output


def verify_training(study, job, output, reference, dataset=None):
    flags = job['argv'][2:]
    if dataset is None and '--dataset' in flags:
        dataset = ROOT/flags[flags.index('--dataset')+1]
    summary = read(output/'summary.json')
    config = read(output/'run_config.json')
    expected = dict(method=job['method'], seed=job['seed'], steps=END, model_sha256=study['model_sha256'],
                    soft_config=study['config'], backend='cpu', reward_version='S12-R0',
                    jitter=study['jitter'], checkpoint=None, bc_phase_only='--bc-phase-only' in flags)
    for field, convert in (('evals', int), ('eval_count', int), ('eval_start', int), ('std', float),
                           ('learning_rate', float), ('hand_offset_z', float), ('bc_updates', int)):
        option = '--'+field.replace('_', '-')
        if option in flags:
            expected[field] = convert(flags[flags.index(option)+1])
    if dataset is not None:
        expected.update(dataset=str(dataset.resolve()), dataset_sha256=digest(dataset),
                        bc_input_columns=[87, 88, 89])
    else:
        expected['dataset'] = None
    if reference is not None:
        expected['reference_sha256'] = digest(reference)
    else:
        expected['reference_sha256'] = study['inputs']['artifacts/orca_benchmark_suite/S09/inputs/reference.npz']
    if (summary['status'] != 'completed' or [r['step'] for r in summary['rows']] != list(STEPS)
            or any(config.get(k) != value for k, value in expected.items())):
        raise ValueError(f'S12 new training does not bind the original experiment: {output}')


def panel(run, arm, step, condition, seeds, anchors, workers, reference=None, *, batch_limit=None,
          minimum_memory=None, preserve_worker_count=False, resumable_evaluation=False, cpu_only=False):
    output = OUTPUT/'heldout'/condition/arm/f'step_{step:09d}'
    with hold_output(output):
        identity = output/'batch_protocol.json'
        if preserve_worker_count and identity.is_file():
            workers = read(identity)['workers']
        return evaluate_panel(run, arm, step, condition, seeds, anchors, workers, reference, output,
                              batch_limit=batch_limit, minimum_memory=minimum_memory,
                              resumable_evaluation=resumable_evaluation, cpu_only=cpu_only)


def evaluate_panel(run, arm, step, condition, seeds, anchors, workers, reference, output, *, batch_limit=None,
                   minimum_memory=None, resumable_evaluation=False, cpu_only=False):
    weight = run/f'step_{step:09d}/params.pkl'
    is_reference = arm.startswith('reference')
    expected_sha = None if is_reference else digest(weight)
    if not (output/'summary.json').is_file():
        lock = output/'batch_protocol.json'
        if output.exists() and not lock.is_file():
            keep_partial(output)
        output.mkdir(parents=True, exist_ok=True)
        identity = dict(source_config_sha256=digest(run/'run_config.json'), checkpoint_sha256=expected_sha,
                        condition=condition, seeds=seeds, workers=workers, batch_size=PANEL_BATCH,
                        reference_sha256=read(run/'run_config.json')['reference_sha256'])
        if lock.is_file() and read(lock) != identity:
            raise ValueError(f'Cannot resume an S12 panel with different inputs: {output}')
        write(lock, identity)
        control = ('--reference',) if is_reference else ('--checkpoint', weight)
        rows, template = [], None
        new_batches = 0
        for offset in range(0, len(seeds), PANEL_BATCH):
            batch = seeds[offset:offset+PANEL_BATCH]
            folder = output/'batches'/f'seed_{batch[0]}'
            if not (folder/'summary.json').is_file():
                if batch_limit is not None and new_batches >= batch_limit:
                    return None
                wait_memory(minimum_memory)
                if folder.exists() and not (resumable_evaluation and (folder/EVALUATION_PROGRESS).is_file()):
                    keep_partial(folder)
                folder.parent.mkdir(exist_ok=True)
                entry('evaluate', ('--run', run, '--output', folder, '--condition', condition, '--eval-start', batch[0],
                                   '--eval-count', len(batch), '--physics-workers', workers, *control), reference,
                      resumable_evaluation=resumable_evaluation, cpu_only=cpu_only)
                new_batches += 1
            cases = check_panel(folder, run, condition, batch, anchors[offset:offset+len(batch)], expected_sha)
            config = read(folder/'evaluation_config.json')
            shared = dict(config, eval_start=seeds[0], eval_count=len(seeds))
            if template is None:
                template = shared
                copyfile(folder/'model.xml', output/'model.xml')
                name = f'trajectory_{seeds[0]}.npz'
                copyfile(folder/name, output/name)
            elif shared != template:
                raise ValueError(f'S12 physics or action configuration differs across batches at {folder}')
            rows.extend(cases)
            print(arm, condition, step, len(rows), '/', len(seeds), 'verified', flush=True)
        write(output/'evaluation_config.json', template)
        write(output/'episodes.json', rows)
        write(output/'summary.json', dict(status='completed', count=len(rows),
              success15=float(np.mean([e['success15'] for e in rows])),
              physical_success15=float(np.mean([e['physical_success15'] for e in rows])),
              hold_sec=float(np.mean([e['best_hold_sec'] for e in rows])),
              strain_max=max(e['max_principal_strain'] for e in rows),
              depth_max=max(e['max_penetration_m'] for e in rows)))
    rows = check_panel(output, run, condition, seeds, anchors, expected_sha)
    return panel_outcomes(rows, read(output/'evaluation_config.json')['soft_config'])


def failed_quality(rows, config):
    """Record whole-episode threshold exceedances among strict failures."""
    failed = [row for row in rows if not row['success15']]
    return dict(failed=len(failed), physical_hold=sum(row['physical_success15'] for row in failed),
                ended_before_support_retracted=[row['seed'] for row in failed
                                                if row['duration_sec'] < config['release_sec']+.5],
                forbidden_limit_exceeded=[row['seed'] for row in failed if row['forbidden_force_max_n'] >= .02],
                strain_limit_exceeded=[row['seed'] for row in failed if row['max_principal_strain'] > config['max_strain']],
                depth_limit_exceeded=[row['seed'] for row in failed if row['max_penetration_m'] > config['max_penetration']],
                force_limit_exceeded=[row['seed'] for row in failed if row['peak_force_n'] > config['max_force']])


def panel_outcomes(rows, config):
    return dict(strict=np.asarray([row['success15'] for row in rows], dtype=float),
                physical=sum(row['physical_success15'] for row in rows),
                strain_max=max(row['max_principal_strain'] for row in rows),
                penetration_max=max(row['max_penetration_m'] for row in rows),
                failed_episode_quality=failed_quality(rows, config))


def check_panel_configuration(output, run, condition, seeds, expected_sha):
    config = read(output/'evaluation_config.json')
    if (config['source_config_sha256'] != digest(run/'run_config.json') or config['condition'] != condition
            or config['checkpoint_sha256'] != expected_sha or config['eval_start'] != seeds[0]
            or config['eval_count'] != len(seeds)
            or config['reference_sha256'] != read(run/'run_config.json')['reference_sha256']):
        raise ValueError(f'S12 evaluated a different run or scene: {output}')
    registered = read(ARCHIVE/'evaluation'/condition/'reference'/'evaluation_config.json')
    physical_fields = ('model_sha256', 'soft_config', 'jitter', 'changes')
    if any(config[key] != registered[key] for key in physical_fields):
        raise ValueError(f'S12 physics or scoring differs from the registered condition at {output}')
    if digest(output/'model.xml') != config['model_sha256']:
        raise ValueError(f'S12 scored a different physical model at {output}')
    return config


def check_panel(output, run, condition, seeds, anchors, expected_sha):
    check_panel_configuration(output, run, condition, seeds, expected_sha)
    rows = verified_cases(output, seeds)
    np.testing.assert_allclose([row['initial_offset_m'] for row in rows], anchors, atol=1e-8, rtol=0)
    return rows


def check_committed_groups(output, run, condition, seeds, anchors, expected_sha):
    state = read(output/EVALUATION_PROGRESS)
    rows = state['rows']
    if not rows:
        return rows
    config = check_panel_configuration(output, run, condition, seeds, expected_sha)
    workers = config['physics_workers']
    size = len(rows)
    sources = state['identity']['source_sha256']
    if (state['identity']['configuration'] != config or not 0 < workers <= len(seeds)
            or size > len(seeds) or (size != len(seeds) and size % workers)
            or [row['seed'] for row in rows] != seeds[:size]
            or any(type(row[key]) is not bool for row in rows for key in ('success15', 'physical_success15'))
            or state['first_trace_sha256'] != digest(output/f'trajectory_{seeds[0]}.npz')):
        raise ValueError(f'S12 group results do not match their committed journal: {output}')
    if ('s19_s12_eval_resume.py' not in sources or any(
            Path(name).name != name or digest(ROOT/'scripts'/name) != expected
            for name, expected in sources.items())):
        raise ValueError(f'S12 group results were written by different replay sources: {output}')
    np.testing.assert_allclose([row['initial_offset_m'] for row in rows], anchors[:size], atol=1e-8, rtol=0)
    return rows


def same_replay_traces(left, right, seed):
    if (left/'episodes.json').read_bytes() != (right/'episodes.json').read_bytes():
        return False
    trace = f'trajectory_{seed}.npz'
    with np.load(left/trace, allow_pickle=False) as a, np.load(right/trace, allow_pickle=False) as b:
        if a.files != b.files:
            return False
        for name in a.files:
            x, y = a[name], b[name]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                return False
    return True


def validate_nominal_replay_workers(study, anchors, mapped, default, minimum):
    if default != 2 or minimum is None:
        return default
    try:
        cgroup = next((line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                       if line.startswith('0::')), None)
    except OSError:
        return default
    if cgroup is None:
        return default
    group = Path('/sys/fs/cgroup')/cgroup.lstrip('/')
    if not (group/'memory.max').is_file() or not (group/'memory.peak').is_file():
        return default
    capacity = (group/'memory.max').read_text().strip()
    if not capacity.isdecimal() or int(capacity) < 3*1024**3:
        return default
    run = OUTPUT/'training'/f"recovery_R1_s{study['train_seeds'][0]}"
    if not (run/'summary.json').is_file():
        return default
    condition, step = 'nominal', 30_720
    seeds = study['conditions'][condition]['seeds'][:PANEL_BATCH]
    inputs = (Path(__file__), ARCHIVE/'protocol.json', mapped, run/'run_config.json', run/f'step_{step:09d}/params.pkl',
              *(ROOT/'scripts'/name for name in ('s12_soft.py', 's12_physics_worker.py', 's12_physics_pool.py',
                                                  's19_s12_entry.py', 'evaluate_s12_checkpoint.py')))
    scope = dict(step=step, seeds=seeds, capacity_bytes=int(capacity), inputs={str(p): digest(p) for p in inputs})
    key = sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    proof = OUTPUT/'replay_worker_validation'/key/'proof.json'
    with hold_output(proof):
        if proof.is_file():
            return read(proof)['selected_workers']
        timings, outputs = {}, {}
        report = dict(scope, selected_workers=default)
        try:
            for workers in (default, 4):
                output = proof.parent/f'workers{workers}'
                evaluate_panel(run, run.name, step, condition, seeds, anchors[condition][:PANEL_BATCH], workers,
                               mapped, output, minimum_memory=minimum)
                batch = output/'batches'/f'seed_{seeds[0]}'
                start = (batch/'evaluation_config.json').stat().st_mtime_ns
                elapsed = ((batch/'summary.json').stat().st_mtime_ns-start)/1e9
                if elapsed <= 0:
                    raise ValueError(f'Invalid S12 full replay timing at {batch}')
                timings[workers] = elapsed
                outputs[workers] = output
            config = {workers: read(path/'evaluation_config.json') for workers, path in outputs.items()}
            for workers, row in config.items():
                if row.pop('physics_workers') != workers:
                    raise ValueError('S12 full replay used an unexpected worker count')
            equivalent = config[default] == config[4] and same_replay_traces(outputs[default], outputs[4], seeds[0])
            peak = int((group/'memory.peak').read_text())
            report.update(elapsed_seconds=timings, peak_bytes=peak, equivalent=equivalent)
            if equivalent and timings[4] < timings[default] and peak <= int(capacity)-256*1024**2:
                report['selected_workers'] = 4
        except (OSError, KeyError, ValueError, AssertionError, subprocess.CalledProcessError) as error:
            report['error'] = str(error)
        write(proof, report)
        print('S12 nominal replay workers:', report['selected_workers'], proof, flush=True)
        return report['selected_workers']


def verify_mapped_reference(study, output, mapped):
    binding = read(output/'run_config.json')
    summary = read(output/'summary.json')
    if (binding['reference_sha256'] != digest(mapped) or binding['soft_config'] != study['config']
            or binding['model_sha256'] != study['model_sha256'] or binding['method'] != 'reference'
            or binding['steps'] != 0 or summary['status'] != 'completed'
            or [row['step'] for row in summary['rows']] != [0]):
        raise ValueError('S12 reference evaluation uses a different hand, object or mapping')


def reference_runs(study, mapped):
    source = ARCHIVE/'training'/f"ppo_s{study['train_seeds'][0]}"
    output = OUTPUT/'reference_binding_R1'
    with hold_output(output):
        if not (output/'summary.json').is_file():
            if output.exists():
                keep_partial(output)
            config = study['config']
            entry('train', ('--output', output, '--method', 'reference', '--eval-count', 1, '--eval-start', 250100,
                            '--young', config['young'], '--timestep', config['timestep'],
                            '--hand-offset-z', config['hand_offset_z']), mapped)
        verify_mapped_reference(study, output, mapped)
    return (('reference_original', None, source), ('reference_R1', mapped, output))


def expected_panels(study):
    for condition in study['conditions']:
        for seed in study['train_seeds']:
            for arm in TRAINED:
                steps = STEPS if condition == 'nominal' else ((0, END) if arm == 'guided' else (END,))
                for step in steps:
                    yield condition, step, f'{arm}_s{seed}'
        for arm in ('reference_original', 'reference_R1'):
            yield condition, 0, arm


def position_start_panels(study):
    """Matched zero-PPO controls for the first seed's position-transfer result."""
    seed = study['train_seeds'][0]
    return [('position5mm', 0, f'{arm}_s{seed}') for arm in ('recovery_R1', 'residual')]


def audit_heldout(study, old, anchors, costs, mapped):
    """Rebuild the registered comparison from committed holdouts without starting physics."""
    sources = {
        'reference_original': ARCHIVE/'training'/f"ppo_s{study['train_seeds'][0]}",
        'reference_R1': OUTPUT/'reference_binding_R1',
    }
    output = OUTPUT/'verified_holdouts.json'
    planned = list(expected_panels(study))
    position_starts = position_start_panels(study)
    jobs = {(job['method'], job['seed']): job for job in study['jobs']}
    verified_runs = set()
    outcomes = {}
    with hold_output(output):
        for condition, step, arm in (*planned, *position_starts):
            directory = OUTPUT/'heldout'/condition/arm/f'step_{step:09d}'
            if not (directory/'summary.json').is_file():
                continue
            run = sources[arm] if arm in sources else OUTPUT/'training'/arm
            if arm not in verified_runs:
                if arm == 'reference_R1':
                    verify_mapped_reference(study, run, mapped)
                elif arm not in sources:
                    method, seed = arm.rsplit('_s', 1)
                    reference = mapped if method == 'recovery_R1' else None
                    job = jobs['residual' if reference is not None else method, int(seed)]
                    verify_training(study, job, run, reference)
                verified_runs.add(arm)
            weight = None if arm in sources else digest(run/f'step_{step:09d}/params.pkl')
            seeds = study['conditions'][condition]['seeds']
            rows = check_panel(directory, run, condition, seeds, anchors[condition], weight)
            outcomes[condition, step, arm] = panel_outcomes(rows, read(directory/'evaluation_config.json')['soft_config'])
        supplemental = {key: outcomes.pop(key) for key in position_starts if key in outcomes}
        summarize_matrix(study, outcomes, old, costs, output, position_starts=supplemental)
    print(f'S12 independently verified holdouts: {len(outcomes)}/{len(planned)}; '
          f'matched position starts: {len(supplemental)}/{len(position_starts)}', flush=True)


def nominal_learning_curves(study, outcomes, mapped_arm, controls, *, horizon=END):
    """Compare methods with every checkpoint through the same horizon on matched seeds."""
    if horizon not in STEPS[1:]:
        raise ValueError('S12 learning comparisons require a positive registered checkpoint')
    steps = np.asarray(STEPS[:STEPS.index(horizon)+1])
    curves, scores = {}, {}
    for arm in (mapped_arm, *controls):
        for seed in study['train_seeds']:
            label = f'{arm}_s{seed}'
            keys = [('nominal', step, label) for step in steps]
            if not all(key in outcomes for key in keys):
                continue
            scores[arm, seed] = np.stack([outcomes[key]['strict'] for key in keys])
            rates = scores[arm, seed].mean(axis=1)
            stricter = {threshold: convergence(steps, rates, threshold) for threshold in SENSITIVITY_THRESHOLDS}
            curves[label] = dict(rates=rates.tolist(), **convergence(steps, rates, .75),
                                 stricter_thresholds=stricter)

    comparisons = {}
    for control in controls:
        seeds = [seed for seed in study['train_seeds']
                 if (mapped_arm, seed) in scores and (control, seed) in scores]
        if not seeds:
            continue
        delta = np.stack([scores[mapped_arm, seed]-scores[control, seed] for seed in seeds])
        area = np.trapezoid(delta, steps, axis=1)/horizon
        effects = dict(initial=delta[:, 0], terminal=delta[:, -1], auc=area,
                       auc_above_initial=area-delta[:, 0],
                       terminal_gain_above_initial=delta[:, -1]-delta[:, 0])
        cases = {key: dict(difference=float(values.mean()),
                           crossed_bootstrap_95=bootstrap_interval(values) if len(seeds) > 1 else None,
                           case_bootstrap_95=bootstrap_interval(values) if len(seeds) == 1 else None)
                 for key, values in effects.items()}
        confirmations = {arm: {seed: curves[f'{arm}_s{seed}']['confirmation_step'] for seed in seeds}
                         for arm in (mapped_arm, control)}
        capped_means = {arm: float(np.mean([horizon if step is None else step for step in by_seed.values()]))
                        for arm, by_seed in confirmations.items()}
        sensitivity = {}
        for threshold in SENSITIVITY_THRESHOLDS:
            by_arm = {}
            for arm in (mapped_arm, control):
                selected = {seed: curves[f'{arm}_s{seed}']['stricter_thresholds'][threshold] for seed in seeds}
                by_arm[arm] = dict(
                    initially_at_threshold=sum(row['first'] >= threshold for row in selected.values()),
                    confirmation_steps_by_seed={seed: row['confirmation_step'] for seed, row in selected.items()},
                    sustained_confirmation_steps_by_seed={
                        seed: row['confirmation_step_sustained_to_end'] for seed, row in selected.items()})
            sensitivity[threshold] = by_arm
        comparisons[control] = dict(mapped_arm=mapped_arm, training_seeds=seeds,
                                    cases_per_seed=delta.shape[-1], threshold=.75, horizon_steps=horizon,
                                    confirmation_steps_by_seed=confirmations,
                                    confirmed_count={arm: sum(step is not None for step in times.values())
                                                     for arm, times in confirmations.items()},
                                    capped_mean_confirmation_steps=capped_means,
                                    capped_mean_confirmation_difference_steps=capped_means[mapped_arm]-capped_means[control],
                                    stricter_thresholds=sensitivity,
                                    effects=cases)
    return curves, comparisons


def nominal_prefix_comparisons(study, outcomes, mapped_arm, controls):
    """Report earlier horizons as each set of matched checkpoints becomes available."""
    comparisons = {}
    for horizon in STEPS[1:-1]:
        _, matched = nominal_learning_curves(study, outcomes, mapped_arm, controls, horizon=horizon)
        if matched:
            comparisons[horizon] = matched
    return comparisons


def paired_checkpoint_gain(outcomes, condition, step, mapped_arm, control, seeds):
    """Compare gains from step zero on the matched cases for each training seed."""
    if step == 0:
        return None
    arms = (mapped_arm, control)
    matched = [seed for seed in seeds if all((condition, 0, f'{arm}_s{seed}') in outcomes for arm in arms)]
    if not matched:
        return None
    gains = []
    for arm in arms:
        gains.append(np.stack([outcomes[condition, step, f'{arm}_s{seed}']['strict']-
                               outcomes[condition, 0, f'{arm}_s{seed}']['strict'] for seed in matched]))
    left, right = gains
    delta = left-right
    interval = bootstrap_interval(delta)
    return dict(training_seeds=matched, cases_per_seed=delta.shape[1],
                mapped_gain=float(left.mean()), comparator_gain=float(right.mean()),
                difference=float(delta.mean()), crossed_bootstrap_95=interval if len(matched) > 1 else None,
                case_bootstrap_95=interval if len(matched) == 1 else None)


def summarize_matrix(study, outcomes, old, costs, output=OUTPUT/'matched_matrix.json', *, position_starts=None):
    position_starts = position_starts or {}
    gain_inputs = outcomes | position_starts
    comparisons = {}
    for condition in study['conditions']:
        for step in (STEPS if condition == 'nominal' else (END,)):
            for arm in TRAINED[1:]:
                matched = [seed for seed in study['train_seeds'] if
                           all((condition, step, f'{family}_s{seed}') in outcomes for family in ('recovery_R1', arm))]
                if not matched:
                    continue
                rows = np.stack([outcomes[condition, step, f'recovery_R1_s{s}']['strict']-
                                 outcomes[condition, step, f'{arm}_s{s}']['strict'] for s in matched])
                interval = bootstrap_interval(rows)
                summary = dict(
                    seeds=matched, difference=float(rows.mean()),
                    crossed_bootstrap_95=interval if len(matched) > 1 else None,
                    case_bootstrap_95=interval if len(matched) == 1 else None)
                gain = paired_checkpoint_gain(gain_inputs, condition, step, 'recovery_R1', arm, matched)
                if gain is not None:
                    summary['gain_from_step_zero'] = gain
                comparisons[f'{condition}/{step}/{arm}'] = summary
    curves, learning = nominal_learning_curves(study, outcomes, TRAINED[0], TRAINED[1:])
    prefixes = nominal_prefix_comparisons(study, outcomes, TRAINED[0], TRAINED[1:])
    target = set(expected_panels(study))
    def panel_records(results):
        return {f'{c}/{st}/{a}': dict(v, strict=int(v['strict'].sum()), count=len(v['strict']))
                for (c, st, a), v in results.items()}

    write(output, dict(complete=outcomes.keys() == target, protocol_sha256=digest(ARCHIVE/'protocol.json'),
          historical=old, mapping_cost=costs,
          online_steps=list(STEPS), bc_initial_is_guided_step_zero=True, panels=panel_records(outcomes),
          covered_panels=len(outcomes), expected_panels=len(target),
          position_start_controls=dict(panels=panel_records(position_starts),
                                       expected_panels=len(position_start_panels(study))),
          convergence=curves, nominal_learning_comparisons=learning,
          nominal_prefix_comparisons=prefixes, strict_paired_differences=comparisons))


def audit_development(study):
    """Verify recorded development checkpoints without starting physics or training."""
    reference, costs = mapping()
    mapped_hash = digest(reference)
    resampled = {'guided_replay': 'original', 'recovery_guided': 'recovery'}
    anchors, runs = {}, {}
    for seed in study['train_seeds']:
        for arm in (*TRAINED, *resampled):
            label = f'{arm}_s{seed}'
            run = OUTPUT/'training'/label
            if not (run/'metrics.csv').is_file():
                continue
            config = read(run/'run_config.json')
            method = 'guided' if arm in resampled else 'residual' if arm == 'recovery_R1' else arm
            job = next(j for j in study['jobs'] if (j['method'], j['seed']) == (method, seed))
            flags = job['argv']
            expected = {flag: cast(flags[flags.index('--'+flag.replace('_', '-'))+1])
                        for flag, cast in (('eval_start', int), ('eval_count', int), ('steps', int),
                                           ('evals', int), ('learning_rate', float), ('std', float))}
            original = read(ROOT/job['output']/'run_config.json')
            selected = mapped_hash if arm in ('recovery_R1', 'recovery_guided') else original['reference_sha256']
            expected.update(seed=seed, method=method, backend='cpu', reward_version='S12-R0',
                            model_sha256=study['model_sha256'], soft_config=study['config'],
                            reference_sha256=selected, bc_phase_only=method == 'guided')
            if (any(config[key] != value for key, value in expected.items())
                    or digest(run/'model.xml') != config['model_sha256']
                    or any(digest(run/'sources'/name) != value for name, value in config['sources'].items())):
                raise ValueError(f'S12 development configuration changed at {run}')
            if method == 'guided':
                teacher = (OUTPUT/'v2_development'/resampled[arm]/'V2_D01_raise3mm'/'trajectories.npz'
                           if arm in resampled else Path(original['dataset']))
                if (Path(config['dataset']) != teacher or config['dataset_sha256'] != digest(teacher)
                        or config['bc_updates'] != int(flags[flags.index('--bc-updates')+1])
                        or config['bc_input_columns'] != [87, 88, 89]):
                    raise ValueError(f'S12 development demonstration changed at {run}')
            seeds = list(range(expected['eval_start'], expected['eval_start']+expected['eval_count']))
            with (run/'metrics.csv').open() as stream:
                rows = [{key: int(value) if key == 'step' else float(value) for key, value in row.items()}
                        for row in DictReader(stream)]
            steps = [row['step'] for row in rows]
            summary_path = run/'summary.json'
            complete = summary_path.is_file()
            if not steps or steps != list(STEPS[:len(rows)]):
                raise ValueError(f'S12 development metric schedule changed at {run}')
            if complete:
                summary = read(summary_path)
                if steps != list(STEPS) or summary['status'] != 'completed' or summary['rows'] != rows:
                    raise ValueError(f'S12 development summary changed at {run}')
                for metric in ('success15', 'hold_sec'):
                    best = max(rows, key=lambda row: row[metric])
                    expected_metric = dict(first=rows[0][metric], last=rows[-1][metric],
                                           max=best[metric], best_step=best['step'])
                    if summary[metric] != expected_metric:
                        raise ValueError(f'S12 development {metric} summary changed at {run}')
            checkpoints = {}
            for row in rows:
                step = row['step']
                directory = run/f'step_{step:09d}'
                evidence = directory/'episodes.json'
                cases = read(evidence)
                if ([case['seed'] for case in cases] != seeds
                        or any(type(case[key]) is not bool for case in cases for key in ('success15', 'physical_success15'))
                        or np.mean([case['success15'] for case in cases]) != row['success15']
                        or not np.isclose(np.mean([case['best_hold_sec'] for case in cases]), row['hold_sec'])):
                    raise ValueError(f'S12 development episode scores changed at {directory}')
                preview = directory/f'trajectory_{seeds[0]}.npz'
                with np.load(preview, allow_pickle=False) as trace:
                    anchor = trace['offset'][0]
                    np.testing.assert_array_equal(anchor, anchors.setdefault(seed, anchor))
                    if bool(trace['success15'][-1]) != cases[0]['success15']:
                        raise ValueError(f'S12 development preview score changed at {directory}')
                checkpoints[step] = dict(strict=sum(case['success15'] for case in cases),
                    physical=sum(case['physical_success15'] for case in cases),
                    ended_before_lift=sum(case['duration_sec'] < study['config']['lift_start'] for case in cases),
                    strict_failures=[case['seed'] for case in cases if not case['success15']],
                    checkpoint_sha256=digest(directory/'params.pkl'), episodes_sha256=digest(evidence),
                    preview_sha256=digest(preview))
            scores = np.asarray([row['success15'] for row in rows])
            runs[label] = dict(complete=complete, config_sha256=digest(run/'run_config.json'),
                              development_seeds=seeds, checkpoints=checkpoints,
                              convergence=convergence(np.asarray(steps), scores, .75) if len(steps)>1 else None)
    write(OUTPUT/'verified_development_training.json', dict(scheduled_steps=STEPS, threshold=.75,
          training_seeds=study['train_seeds'], mapping_cost=costs, runs=runs))
    print('Verified S12 development checkpoints:',
          {label: len(run['checkpoints']) for label, run in runs.items()}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--audit-development', action='store_true')
    mode.add_argument('--report-heldout', action='store_true', help='Audit completed independent evaluation panels')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument('--minimum-memory-kib', type=int)
    args = parser.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    study, old, anchors = frozen()
    if args.audit_only:
        print('Verified 65 historical S12 panels and 1560 episodes across the five original conditions')
        return
    if args.audit_development:
        audit_development(study)
        return
    ref, costs = mapping()
    if args.report_heldout:
        audit_heldout(study, old, anchors, costs, ref)
        return
    nominal_workers = validate_nominal_replay_workers(study, anchors, ref, args.workers, args.minimum_memory_kib)
    outcomes = {}
    failed = []
    for seed in study['train_seeds']:
        runs = {}
        for arm in TRAINED:
            label = f'{arm}_s{seed}'
            try:
                print(f'S12 train or verify {label}', flush=True)
                runs[arm] = train(study, arm, seed, args.workers, ref, minimum_memory=args.minimum_memory_kib)
            except (OSError, ValueError, AssertionError, subprocess.CalledProcessError) as error:
                print(f'INCOMPLETE {label}: {error}', flush=True)
                failed.append(label)
        for condition, options in study['conditions'].items():
            for step in (STEPS if condition == 'nominal' else (0, END)):
                for arm, run in runs.items():
                    if condition != 'nominal' and step == 0 and arm != 'guided':
                        continue
                    label = f'{arm}_s{seed}'
                    selected = ref if arm == 'recovery_R1' else None
                    try:
                        outcomes[condition, step, label] = panel(
                            run, label, step, condition, options['seeds'], anchors[condition],
                            nominal_workers if condition == 'nominal' else args.workers, selected,
                            minimum_memory=args.minimum_memory_kib, preserve_worker_count=True,
                            resumable_evaluation=True)
                    except (OSError, ValueError, AssertionError, subprocess.CalledProcessError) as error:
                        print(f'INCOMPLETE {label} {condition} {step}: {error}', flush=True)
                        failed.append((label, condition, step))
                summarize_matrix(study, outcomes, old, costs)
        if not failed:
            audit_heldout(study, old, anchors, costs, ref)
    if not (OUTPUT/'reference_binding_R1/summary.json').is_file():
        wait_memory(args.minimum_memory_kib)
    for name, reference, control in reference_runs(study, ref):
        for condition, options in study['conditions'].items():
            outcomes[condition, 0, name] = panel(
                control, name, 0, condition, options['seeds'], anchors[condition], args.workers, reference,
                minimum_memory=args.minimum_memory_kib)
            summarize_matrix(study, outcomes, old, costs)
    if failed:
        raise RuntimeError(f'S12 has unfinished runs: {failed}')
    audit_heldout(study, old, anchors, costs, ref)


if __name__ == '__main__':
    main()
