"""Continue CAP short-training replay through the historical evaluation smoke tests."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_s19_cap_development import OUT as TRAINING, archived, destination, points
import run_s19_cap_development as development
from run_s19_fixed_cap import evaluation, fitted, write
from run_s19_s12_development import wait_memory
from s19_fixed_cap_scout import FORMAL, ROOT, digest, read


OUT = TRAINING/'evaluation_smokes'
RUNTIME = 'CAP39_batch128_runtime'
SOURCE_RUNS = {
    'CAP31_auditable_residual_smoke': 4096,
    'CAP35_auditable_bc_smoke': 0,
    'CAP36_auditable_guided_initialization': 0,
}
SEEDS = [19020, 19021]
SCENARIOS = ('nominal', 'mass05', 'mass15', 'friction07', 'friction13')
VOLUMES = ('CAP37_eval_nominal_smoke', 'CAP38_evaluation_suite_smoke', 'CAP40_independent_evaluation_smoke')


def archived_panels():
    cases = {}
    for volume in VOLUMES:
        paths = sorted((FORMAL/volume).rglob('report.json'))
        if len(paths) != (1 if volume.startswith('CAP37') else 17):
            raise ValueError(f'Archived evaluation coverage differs at {volume}')
        for path in paths:
            report = read(path)
            source = Path(report['run'])
            job, condition, baseline = source.name, report['scenario'], report['baseline']
            cfg, steps = archived(job)
            weight = source/f'step_{SOURCE_RUNS[job]:09d}'/'params.pkl'
            model = path.with_name('model.mjb')
            trajectory = path.with_name('trajectories.npz')
            if (source != FORMAL/job or steps[-1] != SOURCE_RUNS[job] or condition not in SCENARIOS
                    or report['seeds'] != SEEDS or not report['development']
                    or report['checkpoint_sha256'] != (digest(weight) if baseline is None else None)
                    or report['model_source_sha256'] != cfg['model_sha256']
                    or report['reference_sha256'] != cfg['reference_sha256']
                    or report['model_sha256'] != digest(model) or report['trace_sha256'] != digest(trajectory)):
                raise ValueError(f'CAP archived test identity differs at {path}')
            with np.load(trajectory, allow_pickle=False) as trace:
                np.testing.assert_array_equal(trace['success'][:, -1].astype(bool) & trace['alive'][:, -1],
                                              report['independent_audit']['episodes']['success'])
                initial = trace['reset_qpos'][:, 0]
            key = job, condition, baseline
            signature = {k: report[k] for k in ('metrics', 'overrides', 'model_sha256', 'trace_sha256')}
            record = cases.setdefault(key, dict(signature=signature, reports=[], initial=initial.tolist()))
            if record['signature'] != signature:
                raise ValueError(f'Repeated CAP smoke tests differ at {path}')
            record['reports'].append(str(path.relative_to(ROOT)))
    expected = {(job, scene, baseline) for job in SOURCE_RUNS for scene in
                (SCENARIOS if SOURCE_RUNS[job] else ('nominal',)) for baseline in
                ((None, 'video', 'initial') if SOURCE_RUNS[job] else (None,))}
    if cases.keys() != expected:
        raise ValueError('The archived CAP smoke test matrix is incomplete')
    return cases


def archive_runtime():
    development.JOBS[RUNTIME] = ('residual', 8192, (0, 8192))
    cfg, milestones = archived(RUNTIME)
    if (cfg['num_envs'], cfg['batch_size'], cfg['eval_count']) != (128, 128, 2):
        raise ValueError('CAP39 used a different runtime measurement')
    _, rows = points(FORMAL/RUNTIME, cfg, milestones)
    return cfg, rows


def eval_protocol(cases):
    cfg = read(FORMAL/'CAP31_auditable_residual_smoke'/'run_config.json')
    scenarios = {}
    for key, record in cases.items():
        condition = key[1]
        expected = scenarios.setdefault(condition, record['signature']['overrides'])
        if expected != record['signature']['overrides']:
            raise ValueError(f'CAP physical test interventions disagree in {condition}')
    return dict(model=cfg['model'], reference=cfg['reference'], scenarios=scenarios, evaluation_seeds=SEEDS)


def evaluate(args):
    job, scenario = args.job, args.scenario
    baseline = args.baseline if args.baseline != 'policy' else None
    protocol = eval_protocol(archived_panels())
    run = destination(args.arm, job)
    mapped, _ = fitted(protocol)
    reference = mapped if args.arm == 'recovery' and SOURCE_RUNS[job] and baseline != 'initial' else None
    path = OUT/args.arm/job/scenario/args.baseline
    evaluation(run, path, scenario, SOURCE_RUNS[job], protocol, reference, baseline, SEEDS)


def run_runtime(arm):
    archive_runtime()
    development.OUT = OUT/'batch128'
    development.train(RUNTIME, arm)


def report_runtime():
    archived_config, original = archive_runtime()
    config_hash = digest(FORMAL/RUNTIME/'run_config.json')
    _, mapping = fitted(archived_config)
    rows, initial = {}, None
    for arm in development.ARMS:
        path = OUT/'batch128'/arm/RUNTIME
        config = read(path/'run_config.json')
        receipt = read(path/'s19.json')
        keys = (*development.SCALARS, 'method', 'evaluation_seeds', 'model_sha256', 'reference_sha256')
        if (any(config[key] != archived_config[key] for key in keys)
                or receipt['archived_config_sha256'] != config_hash or receipt['backend'] != 'cpu'
                or receipt['arm'] != arm or receipt['mapping'] != (mapping if arm == 'recovery' else None)):
            raise ValueError(f'CAP expanded sampler comparison does not match its source at {path}')
        resets, rows[arm] = points(path, config, (0, 8192))
        if initial is not None:
            np.testing.assert_array_equal(resets, initial)
        initial = resets
    write(OUT/'batch128/verified_progress.json', dict(historical=original, matched=rows,
          archived_config_sha256=config_hash, shared_development_resets=archived_config['evaluation_seeds']))


def audit():
    cases = archived_panels()
    cfg, rows = archive_runtime()
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/'archive.json', dict(archived_reports=sum(len(r['reports']) for r in cases.values()),
         distinct_panels=len(cases), cases={'/'.join((job, scene, baseline or 'policy')): item
                                           for (job, scene, baseline), item in cases.items()},
         batch128=dict(config_sha256=digest(FORMAL/RUNTIME/'run_config.json'),
                       batch_size=cfg['batch_size'], rows=rows)))
    return cases


def workflow(minimum, *, report_only=False):
    cases = audit()
    protocol = eval_protocol(cases)
    mapped, _ = fitted(protocol)
    results = {}
    for (job, scenario, baseline), original in cases.items():
        arms = ('original',) if baseline == 'initial' else development.ARMS
        name = baseline or 'policy'
        measured = {}
        for arm in arms:
            path = OUT/arm/job/scenario/name
            if not (path/'report.json').is_file():
                if report_only:
                    raise FileNotFoundError(f'Pending CAP evaluation at {path}')
                wait_memory(minimum)
                subprocess.run([sys.executable, '-u', __file__, '--job', job, '--scenario', scenario,
                                '--baseline', name, '--arm', arm], cwd=ROOT, check=True)
            record = read(path/'report.json')
            if (record['seeds'] != SEEDS or record['baseline'] != baseline or record['scenario'] != scenario
                    or not record['development']
                    or record['trace_sha256'] != digest(path/'trajectories.npz')):
                raise ValueError(f'CAP smoke test differs from its original protocol at {path}')
            reference = mapped if arm == 'recovery' and SOURCE_RUNS[job] else None
            measured[arm] = evaluation(destination(arm, job), path, scenario, SOURCE_RUNS[job],
                                       protocol, reference, baseline, SEEDS)
            with np.load(path/'initial_states.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['seeds'], SEEDS)
                np.testing.assert_allclose(data['qpos'], original['initial'], atol=1e-7, rtol=0)
        results[f'{job}/{scenario}/{name}'] = measured
        if not report_only or len(results) == len(cases):
            write(OUT/'verified_progress.json', dict(expected_panels=29,
                  complete_panels=sum(map(len, results.values())), cases=results))
    if not report_only:
        for arm in development.ARMS:
            wait_memory(max(minimum, 4_194_304))
            subprocess.run([sys.executable, '-u', __file__, '--batch128', '--arm', arm], cwd=ROOT, check=True)
    report_runtime()


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--batch128', action='store_true')
    mode.add_argument('--report-only', action='store_true')
    parser.add_argument('--job', choices=SOURCE_RUNS)
    parser.add_argument('--scenario', choices=SCENARIOS)
    parser.add_argument('--baseline', choices=('policy', 'initial', 'video'))
    parser.add_argument('--arm', choices=development.ARMS)
    parser.add_argument('--minimum-memory-kib', type=int, default=2_950_000)
    args = parser.parse_args()
    os.environ['JAX_PLATFORMS'] = 'cpu'
    playground = str(ROOT/'Aero-Hand/sim_rl/mujoco_playground')
    os.environ['PYTHONPATH'] = playground+os.pathsep+os.environ.get('PYTHONPATH', '')
    sys.path.insert(0, playground)
    if args.audit:
        cases = audit()
        print('Archived CAP evals', sum(len(r['reports']) for r in cases.values()), 'panels', len(cases), 'unique', flush=True)
    elif args.report_only and not any((args.job, args.scenario, args.baseline, args.arm)):
        workflow(args.minimum_memory_kib, report_only=True)
        print('Verified 29 CAP evaluation panels and both CAP39 runs', flush=True)
    elif args.batch128 and args.arm:
        run_runtime(args.arm)
    elif args.job and args.scenario and args.baseline and args.arm:
        evaluate(args)
    elif not any((args.batch128, args.report_only, args.job, args.scenario, args.baseline, args.arm)):
        workflow(args.minimum_memory_kib)
    else:
        parser.error('Use a full CAP evaluation or runtime recipe')


if __name__ == '__main__':
    main()
