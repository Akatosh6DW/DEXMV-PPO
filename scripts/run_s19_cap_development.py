"""Repeat the archived fixed-wrist CAP interface and short-learning experiments."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import subprocess
import sys
from time import sleep, time_ns
from unittest.mock import patch

import numpy as np

from report_s19_cube import convergence
from run_s19_fixed_cap import CPU_GATE, SUITE, factory, fitted, write
from s19_fixed_cap_scout import FORMAL, ROOT, digest, read


OUT = SUITE/'early_development'
JOBS = {
    'CAP25_residual_train_smoke': ('residual', 16384, (0, 8192, 16384)),
    'CAP26_pure_train_smoke': ('pure', 16384, (0, 8192, 16384)),
    'CAP28_video_teacher_dataset': ('pure', 0, (0,)),
    'CAP29_bc_smoke': ('bc', 0, (0,)),
    'CAP30_guided_train_smoke': ('guided', 16384, (0, 8192, 16384)),
    'CAP31_auditable_residual_smoke': ('residual', 4096, (0, 4096)),
    'CAP35_auditable_bc_smoke': ('bc', 0, (0,)),
    'CAP36_auditable_guided_initialization': ('guided', 0, (0,)),
}
TEACHER = 'CAP28_video_teacher_dataset'
PURE = 'CAP26_pure_train_smoke'
ARMS = ('original', 'recovery')
SCALARS = ('steps', 'evals', 'eval_count', 'eval_start', 'num_envs', 'batch_size',
           'seed', 'std', 'learning_rate', 'tactile')


def metrics(path):
    with (path/'metrics.csv').open() as stream:
        return [{key: int(val) if key == 'step' else float(val) for key, val in row.items()}
                for row in csv.DictReader(stream)]


def points(run, config, expected):
    rows = metrics(run)
    complete = read(run/'complete.json')
    if ([row['step'] for row in rows] != list(expected) or not complete['complete']
            or complete['last'] != rows[-1]
            or digest(run/complete['final_checkpoint']/'params.pkl') != complete['final_params_sha256']):
        raise ValueError(f'Incomplete or changed CAP checkpoints at {run}')
    initial = None
    paths = []
    for row in rows:
        path = run/f"step_{row['step']:09d}"/'trajectories.npz'
        with np.load(path, allow_pickle=False) as trace:
            active, alive = trace['active'].astype(bool), trace['alive'].astype(bool)
            if active.shape != (config['eval_count'], 400):
                raise ValueError(f'Wrong number of CAP rollouts at {path}')
            np.testing.assert_array_equal(active, np.c_[np.ones(len(active), bool), alive[:, :-1]])
            released = ~trace['thread_active'].astype(bool)
            np.testing.assert_array_equal(trace['released'], released)
            eligible = released & (trace['lift'] >= .018) & trace['paired'].astype(bool)
            valid = trace['valid'].astype(bool)
            if np.any(valid & ~eligible):
                raise ValueError(f'Impossible CAP success at {path}')
            count = np.zeros(len(active), dtype=int)
            for t in range(400):
                count = np.where(valid[:, t], count+1, 0)
            succeeded = (count >= 20) & alive[:, -1]
            np.testing.assert_array_equal(succeeded, (trace['success'][:, -1] > 0) & alive[:, -1])
            np.testing.assert_allclose([row['success'], row['release_rate'], row['mean_max_degrees']],
                                       [succeeded.mean(), np.any(released & alive, axis=1).mean(),
                                        np.max(np.where(active, trace['degrees'], -np.inf), axis=1).mean()],
                                       atol=1e-5, rtol=0)
            starts = trace['reset_qpos'][:, 0]
            if initial is not None:
                np.testing.assert_array_equal(initial, starts)
            initial = starts
        paths.append(dict(step=row['step'], trace_sha256=digest(path), row=row))
    return initial, paths


def archived(job):
    directory = FORMAL/job
    config = read(directory/'run_config.json')
    role, budget, steps = JOBS[job]
    if ((config['method'], config['steps'], config['seed']) != (role, budget, 1801)
            or config['evaluation_seeds'] != list(range(config['eval_start'], config['eval_start']+config['eval_count']))
            or bool(config.get('collect')) != (job == TEACHER)
            or config['model_sha256'] != digest(Path(config['model'])/'model.xml')
            or config['reference_sha256'] != digest(config['reference'])
            or config['gate_sha256'] != digest(config['gate'])
            or any(digest(directory/name) != checksum for name, checksum in config['sources'].items())):
        raise ValueError(f'CAP archived recipe changed at {directory}')
    for field in ('dataset', 'bc_checkpoint'):
        reference = config.get(field)
        if reference and digest(reference) != config[f'{field}_sha256']:
            raise ValueError(f'CAP archived input changed at {reference}')
    return config, steps


def audit():
    rigs = {}
    for job in JOBS:
        config, steps = archived(job)
        initial, rows = points(FORMAL/job, config, steps)
        rigs[job] = dict(config_sha256=digest(FORMAL/job/'run_config.json'),
                         seeds=config['evaluation_seeds'], episodes=len(initial)*len(rows), checkpoints=rows)
    verify_dataset(FORMAL/TEACHER)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/'archive.json', rigs)
    print('CAP archived short experiments', len(rigs), 'rollouts', sum(r['episodes'] for r in rigs.values()), flush=True)


def verify_dataset(path):
    manifest = read(path/'dataset_manifest.json')
    source = path/'step_000000000/trajectories.npz'
    data = path/'dataset.npz'
    if (manifest['dataset_sha256'] != digest(data) or manifest['source_trace_sha256'] != digest(source)
            or (manifest['source_video_count'], manifest['train_episodes'], manifest['validation_episodes']) != (1, 24, 8)
            or manifest['seeds'] != list(range(18100, 18132)) or not manifest['no_cap_state_override']):
        raise ValueError(f'CAP demonstration split changed at {path}')
    with np.load(data, allow_pickle=False) as dataset, np.load(source, allow_pickle=False) as trace:
        for key in ('obs', 'action', 'active'):
            np.testing.assert_array_equal(dataset[key], trace[key])
    return data


def destination(arm, job):
    return OUT/('shared' if job == PURE else arm)/job


def train(job, arm):
    import jax
    import train_oakink_cap as legacy
    from audit_oakink_cap_run import audit_trace
    from s19_ppo_resume import instrument

    config, steps = archived(job)
    if jax.default_backend() != 'cpu':
        raise RuntimeError('CAP development arms share the CPU simulation backend')
    output = destination(arm, job)
    role = config['method']
    path, mapping = fitted(config) if arm == 'recovery' and (role == 'residual' or job == TEACHER) else (None, None)
    dataset = verify_dataset(destination(arm, TEACHER)) if role == 'bc' else None
    bc = None
    if role == 'guided':
        parent = Path(config['bc_checkpoint']).parent.name
        bc_run = destination(arm, parent)
        if read(bc_run/'s19.json')['dataset_sha256'] != digest(verify_dataset(destination(arm, TEACHER))):
            raise ValueError(f'CAP guided ancestry changed at {bc_run}')
        bc = bc_run/'bc_params.pkl'
    binding = dict(arm='shared' if job == PURE else arm, archived_config_sha256=digest(FORMAL/job/'run_config.json'),
                   mapping=mapping, dataset_sha256=digest(dataset) if dataset else None,
                   parent_sha256=digest(bc) if bc else None, wrapper_sha256=digest(__file__),
                   trainer_sha256=digest(legacy.__file__), backend='cpu')
    record = output/'s19.json'
    if record.is_file() and read(record) != binding:
        raise ValueError(f'CAP development provenance differs at {output}')
    if not record.is_file():
        if output.exists():
            output.rename(output.with_name(f'{output.name}.partial.{time_ns()}'))
        args = ['--method', role, '--model', config['model'], '--reference', config['reference'],
                '--gate', str(CPU_GATE), '--output', str(output)]
        for name in SCALARS:
            args.extend(('--'+name.replace('_', '-'), str(config[name])))
        if job == TEACHER:
            args.append('--collect')
        if dataset:
            args.extend(('--dataset', str(dataset), '--bc-updates', str(config['bc_updates'])))
        if bc:
            args.extend(('--bc-checkpoint', str(bc)))
        entry, _ = instrument(legacy.main, (
            ('jax.default_backend() == "gpu"', 'jax.default_backend() == "cpu"'),
            ('        np.savez_compressed(checkpoint / "trajectories.npz", **trace)\n',
             '        proof = audit_trace(env, trace)\n'
             '        save(checkpoint/"episode_audit.json", proof)\n'
             '        np.savez_compressed(checkpoint / "trajectories.npz", **trace)\n'),
        ), OakInkCap=factory(legacy.OakInkCap, path), audit_trace=audit_trace, save=write)
        with patch.object(sys, 'argv', [sys.argv[0], *args]):
            entry()
    actual = read(output/'run_config.json')
    if (actual['method'] != role
            or actual['dataset_sha256'] != binding['dataset_sha256']
            or actual['bc_checkpoint_sha256'] != binding['parent_sha256']
            or any(actual[key] != config[key] for key in (*SCALARS, 'evaluation_seeds', 'model_sha256', 'reference_sha256'))):
        raise ValueError(f'CAP development arm differs from the archived interface at {output}')
    original, _ = points(FORMAL/job, config, steps)
    initial, rows = points(output, actual, steps)
    np.testing.assert_allclose(original, initial, atol=2e-7, rtol=0)
    if job == TEACHER:
        verify_dataset(output)
    if role == 'guided':
        if digest(output/'initial_params.pkl') != digest(bc):
            raise ValueError(f'CAP guided did not load the paired BC weights at {output}')
    write(record, binding)
    print(job, arm, 'verified steps', [r['step'] for r in rows], flush=True)


def compare():
    verified = {}
    for job, (_, _, steps) in JOBS.items():
        config, _ = archived(job)
        arms = {}
        for arm in ARMS:
            path = destination(arm, job)
            if (path/'s19.json').is_file():
                _, rows = points(path, config, steps)
                scores = np.asarray([row['row']['success'] for row in rows])
                angles = [row['row']['mean_max_degrees'] for row in rows]
                arms[arm] = dict(checkpoints=rows, success=scores.tolist(), mean_peak_degrees=angles,
                                 convergence=convergence(np.asarray(steps), scores, .75) if len(steps) > 1 else None)
        if arms:
            verified[job] = arms
    write(OUT/'verified_progress.json', dict(expected_runs=2*len(JOBS)-1,
          verified_runs=sum(len(arms) if job != PURE else 1 for job, arms in verified.items()), runs=verified))


def workflow(minimum_memory):
    if not (OUT/'archive.json').is_file():
        audit()
    for job in JOBS:
        for arm in ARMS[:1] if job == PURE else ARMS:
            if not (destination(arm, job)/'s19.json').is_file():
                available = available_memory()
                if available < minimum_memory:
                    print(job, arm, 'waiting for host memory', available, 'KiB', flush=True)
                while available < minimum_memory:
                    sleep(15)
                    available = available_memory()
                subprocess.run([sys.executable, '-u', __file__, '--job', job, '--arm', arm], cwd=ROOT, check=True)
            compare()


def available_memory():
    with Path('/proc/meminfo').open() as stream:
        return int(next(line.split()[1] for line in stream if line.startswith('MemAvailable:')))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--job', choices=JOBS)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--minimum-memory-kib', type=int, default=3_670_016)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))
    if args.audit:
        audit()
    elif args.job and args.arm:
        train(args.job, args.arm)
    elif not args.job and not args.arm:
        workflow(args.minimum_memory_kib)
    else:
        parser.error('Provide both a job and a mapping arm')


if __name__ == '__main__':
    main()
