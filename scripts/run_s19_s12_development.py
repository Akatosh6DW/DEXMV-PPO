"""Repeat the S12 V2 development collection, batch audit and short PPO panel."""

from argparse import ArgumentParser
import csv
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import numpy as np

from report_s19_cube import convergence
from run_s19_s12 import ARCHIVE, OUTPUT, ROOT, digest, keep_partial, mapping, read, write


SOURCE = ARCHIVE.parent
OUT = OUTPUT/'v2_development'
TEACHER = 'V2_D01_raise3mm'
BATCH = 'V2_D02_batch_audit'
RAISE = 'V2_D03_raise6mm'
JOBS = {
    TEACHER: ('collect', 0, 8),
    BATCH: ('reference', 0, 2),
    RAISE: ('collect', 0, 8),
    'V2_T01_residual_5120': ('residual', 5120, 4),
    'V2_T03_ppo_5120': ('ppo', 5120, 4),
    'V2_T04_ppo_std03_5120': ('ppo', 5120, 4),
    'V2_T02_guided_5120': ('guided', 5120, 4),
}
PARAMETERS = ('method', 'steps', 'evals', 'eval_count', 'eval_start', 'seed', 'std',
              'learning_rate', 'bc_updates', 'jitter', 'young', 'timestep', 'hand_offset_z')
PHYSICS = ('orca_s12_env.py', 's12_soft.py', 's12_physics_worker.py')
ARMS = ('original', 'recovery')


def archive(job):
    path = SOURCE/job
    config = read(path/'run_config.json')
    if ((config['method'], config['steps'], config['eval_count']) != JOBS[job]
            or config['seed'] != 25201 or config['reward_version'] != 'S12-R0'
            or config['model_sha256'] != digest(path/'model.xml')
            or any(config['sources'][name] != digest(path/'sources'/name)
                   for name in ('run_s12_job.py', 's12_physics_pool.py', *PHYSICS))
            or any(config['sources'][name] != digest(ROOT/'scripts'/name)
                   for name in PHYSICS)):
        raise ValueError(f'Changed S12 development recipe at {path}')
    if config['dataset'] and digest(Path(config['dataset'])) != config['dataset_sha256']:
        raise ValueError(f'Changed demonstrations for {job}')
    return config


def score(path, config):
    with (path/'metrics.csv').open() as stream:
        rows = [{key: int(val) if key == 'step' else float(val) for key, val in row.items()}
                for row in csv.DictReader(stream)]
    steps = [0, 2560, 5120] if config['steps'] else [0]
    seeds = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
    if [row['step'] for row in rows] != steps:
        raise ValueError(f'Missing S12 development checkpoints at {path}')
    starts, points = None, []
    for row in rows:
        folder = path/f"step_{row['step']:09d}"
        episodes = read(folder/'episodes.json')
        if [episode['seed'] for episode in episodes] != seeds:
            raise ValueError(f'Unexpected reset order at {folder}')
        np.testing.assert_allclose(np.mean([episode['success15'] for episode in episodes]), row['success15'], atol=1e-12)
        mocap_targets, traces = [], {}
        for seed, episode in zip(seeds, episodes, strict=True):
            trace = folder/f'trajectory_{seed}.npz'
            with np.load(trace, allow_pickle=False) as case:
                # Early V2 archives predate explicit offset recording. The
                # mocap path at the first tick carries the same seeded shift.
                mocap_targets.append(case['mocap'][0].tolist())
                if (bool(case['success15'][-1]) != episode['success15']
                        or not all(np.isfinite(case[name]).all() for name in ('qpos', 'vertices', 'ctrl'))):
                    raise ValueError(f'S12 strict outcome differs from the trace at {trace}')
            traces[seed] = digest(trace)
        if starts is not None:
            np.testing.assert_array_equal(starts, mocap_targets)
        starts = mocap_targets
        points.append(dict(row, successes=sum(e['success15'] for e in episodes), traces=traces))
    return points, starts


def check_dataset(path, config):
    manifest = path/'dataset_manifest.json'
    episodes = read(path/'step_000000000/episodes.json')
    seeds = [e['seed'] for e in episodes]
    successful = [e['seed'] for e in episodes if e['success15']]
    if len(successful) < 4:
        if manifest.exists() or (path/'trajectories.npz').exists():
            raise ValueError(f'Insufficient demonstrations but a dataset exists at {path}')
        return None, successful
    data = read(manifest)
    dataset = path/'trajectories.npz'
    if (data['attempted_seeds'] != seeds or data['seeds'] != successful
            or data['dataset_sha256'] != digest(dataset)
            or any(data[k] != config[k] for k in ('model_sha256', 'reference_sha256', 'task_sha256', 'actor_dim'))):
        raise ValueError(f'The S12 demonstration selection changed at {path}')
    with np.load(dataset, allow_pickle=False) as archive_data:
        for i, seed in enumerate(successful):
            with np.load(path/f'step_000000000/trajectory_{seed}.npz', allow_pickle=False) as trace:
                for key in ('obs', 'action'):
                    np.testing.assert_array_equal(archive_data[key][i], trace[key])
    return dataset, successful


def audit():
    outcomes = {}
    for job in JOBS:
        cfg = archive(job)
        rows, _ = score(SOURCE/job, cfg)
        dataset, seeds = check_dataset(SOURCE/job, cfg) if cfg['method'] == 'collect' else (None, None)
        outcomes[job] = dict(config_sha256=digest(SOURCE/job/'run_config.json'), points=rows,
                             demonstration_seeds=seeds, dataset_sha256=digest(dataset) if dataset else None)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/'archive.json', outcomes)
    print('S12 V2 development archive', len(outcomes), 'experiments',
          sum(JOBS[job][2]*len(result['points']) for job, result in outcomes.items()), 'episodes', flush=True)


def destination(job, arm):
    return OUT/('shared' if JOBS[job][0] == 'ppo' else arm)/job


def wait_memory(minimum):
    def available():
        return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                        if line.startswith('MemAvailable:')))
    before = available()
    if before < minimum:
        print('S12 development waiting for memory', before, 'KiB', flush=True)
    while available() < minimum:
        sleep(15)


def run(job, arm, minimum):
    config = archive(job)
    method = config['method']
    workers = config['physics_workers']
    path = destination(job, arm)
    ref, costs = mapping()
    ref_sha = digest(ref) if arm == 'recovery' else config['reference_sha256']
    dataset = None
    if method == 'guided':
        teacher = destination(TEACHER, arm)
        dataset, cases = check_dataset(teacher, read(teacher/'run_config.json'))
        if dataset is None:
            return dict(status='insufficient_teacher_episodes', teacher_successful=len(cases))
    expected = dict(archived_config_sha256=digest(SOURCE/job/'run_config.json'), reference_sha256=ref_sha,
                    fit_sha256=costs['fit_sha256'] if arm == 'recovery' else None,
                    dataset_sha256=digest(dataset) if dataset else None, implementation_sha256=digest(Path(__file__)))
    finished = path/'s19.json'
    if not finished.is_file():
        wait_memory(minimum)
        resume = config['steps'] and (path/'ppo_state.pkl').is_file()
        if path.exists() and not resume:
            keep_partial(path)
        argv = [sys.executable, '-u', ROOT/'scripts/s19_s12_entry.py', '--entry', 'train', '--save-all-previews',
                '--output', path, '--physics-workers', workers]
        for key in PARAMETERS:
            argv.extend(('--'+key.replace('_', '-'), config[key]))
        if arm == 'recovery':
            argv.extend(('--mapped-reference', ref))
        if dataset:
            argv.extend(('--dataset', dataset))
        if config['bc_phase_only']:
            argv.append('--bc-phase-only')
        if resume:
            argv.append('--resume')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.log').open('a') as log:
            rc = subprocess.run(list(map(str, argv)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc and (method != 'collect' or 'Insufficient successful soft-body demonstrations'
                   not in path.with_suffix('.log').read_text().splitlines()[-1]):
            raise RuntimeError(f'S12 development run failed at {path}')
    elif read(finished) != expected:
        raise ValueError(f'S12 development result changed provenance at {path}')
    actual = read(path/'run_config.json')
    if (any(actual[key] != config[key] for key in (*PARAMETERS, 'task_sha256', 'soft_config',
                                                  'model_sha256', 'reward_version', 'bc_phase_only'))
            or actual['reference_sha256'] != ref_sha or actual['physics_workers'] != workers
            or actual['backend'] != 'cpu' or actual.get('dataset_sha256') != expected['dataset_sha256']):
        raise ValueError(f'New S12 development recipe differs at {path}')
    rows, initials = score(path, actual)
    _, historical = score(SOURCE/job, config)
    np.testing.assert_allclose(initials, historical, atol=6e-8, rtol=0)
    demos, kept = check_dataset(path, actual) if method == 'collect' else (None, None)
    sufficient = method != 'collect' or demos is not None
    if sufficient and read(path/'summary.json')['status'] != 'completed':
        raise ValueError(f'S12 did not finish at {path}')
    write(finished, expected)
    scores = np.asarray([row['success15'] for row in rows])
    result = dict(status='completed' if sufficient else 'insufficient_teacher_episodes',
                  points=rows, demonstration_seeds=kept, first_mocap_targets=initials,
                  convergence=convergence(np.asarray([row['step'] for row in rows]), scores, .75)
                  if config['steps'] else None)
    return result


def batch_equivalence(arm):
    original, later = (destination(job, arm) for job in (TEACHER, BATCH))
    if [read(run/'run_config.json')['physics_workers'] for run in (original, later)] != [4, 2]:
        raise ValueError('S12 batch verification requires the historical worker counts')
    first, repeated = original/'step_000000000', later/'step_000000000'
    errors = {}
    for seed in (250100, 250101):
        name = f'trajectory_{seed}.npz'
        with np.load(first/name) as a, np.load(repeated/name) as b:
            for key in ('qpos', 'qvel', 'vertices', 'ctrl', 'loads', 'success15', 'hold_sec'):
                np.testing.assert_array_equal(a[key], b[key])
            errors[seed] = float(np.max(np.abs(a['obs']-b['obs'])))
    return errors


def workflow(minimum):
    audit()
    results = {}
    for job, (method, _, _) in JOBS.items():
        results[job] = {}
        for arm in ARMS[:1] if method == 'ppo' else ARMS:
            print('START', job, arm, flush=True)
            result = run(job, arm, minimum)
            if job == BATCH:
                result['batch_observation_max_error'] = batch_equivalence(arm)
            results[job][arm] = result
            write(OUT/'verified_progress.json', dict(expected_runs=12,
                  evaluated_runs=sum(map(len, results.values())), jobs=results))
            print(job, arm, result['status'], [row['successes'] for row in result.get('points', ())], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int, default=3_670_016)
    args = parser.parse_args()
    if args.audit:
        audit()
    else:
        os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ['PYTHONPATH'] = str(ROOT/'Aero-Hand/sim_rl/mujoco_playground')+os.pathsep+os.environ.get('PYTHONPATH', '')
        workflow(args.minimum_memory_kib)


if __name__ == '__main__':
    main()
