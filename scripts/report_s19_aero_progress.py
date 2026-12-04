"""Verify stored Aero-Hand training and held-out replays without loading MJX."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from run_s19_aero_matrix import (
    ARMS, BASE, DIRECT, EVALUATOR, ROOT, TRAINER, Stage, checkpoint, digest, fit_priors, long_stages,
    read, save, validate_run,
)


OUTPUT = ROOT/'artifacts/orca_benchmark_suite/S19/aero'
METHODS = (*ARMS, 'archived')


def policy_digest(path):
    contents = sha256()
    files = sorted(item for item in path.rglob('*') if item.is_file())
    if not files:
        raise ValueError(f'Missing Aero checkpoint files: {path}')
    for file in files:
        contents.update(file.relative_to(path).as_posix().encode())
        contents.update(bytes.fromhex(digest(file)))
    return contents.hexdigest()


def verify_panel(path, config, prior, weight, seeds, environment, anchors):
    protocol = read(path/'protocol.json')
    environment_config = read(config)
    expected = dict(environment=environment, backend='cpu', seeds=seeds,
                    steps=environment_config['episode_length'], prior_sha256=digest(prior),
                    hold_success_sec=environment_config['reward_config']['hold_success_sec'],
                    control_period_sec=environment_config['ctrl_dt'],
                    config_sha256=digest(config), evaluator_sha256=digest(EVALUATOR),
                    online_ppo_steps=int(weight.name) if weight else 0,
                    checkpoint_sha256=policy_digest(weight) if weight else None)
    identity = tuple(protocol[field] for field in ('xml_sha256', 'dynamics_sha256', 'actuators'))
    if (any(protocol[key] != value for key, value in expected.items())
            or len(identity[-1]) != 6 or anchors.setdefault('identity', identity) != identity):
        raise ValueError(f'Aero replay changed controller, policy, model or test conditions: {path}')
    summary = read(path/'summary.json')
    if summary['cases'] != len(seeds) or [row['seed'] for row in summary['episodes']] != seeds:
        raise ValueError(f'Aero replay case list changed: {path}')
    ever = terminal = 0
    for row in summary['episodes']:
        seed = row['seed']
        with np.load(path/f'trajectory_{seed}.npz', allow_pickle=False) as packet:
            qpos, final, trace = (packet[key] for key in ('initial_qpos', 'final_qpos', 'trace'))
        if (trace.shape != (expected['steps'], 7) or qpos.ndim != 1 or final.shape != qpos.shape
                or not all(np.isfinite(value).all() for value in (trace, qpos, final))):
            raise ValueError(f'Invalid Aero trajectory evidence: {path}/{seed}')
        np.testing.assert_array_equal(qpos, anchors.setdefault(seed, qpos))
        flags = np.flatnonzero(trace[:, 3])
        onset = int(flags[0]+1) if flags.size else None
        if (onset != row['first_success_step'] or bool(trace[-1, 3]) != row['success']
                or not np.isclose(trace[:, 2].max(), row['longest_hold_sec'])
                or row['nonfinite_count'] or trace[:, 6].any()):
            raise ValueError(f'Aero trajectory and hold score disagree: {path}/{seed}')
        ever += int(onset is not None)
        terminal += int(row['success'])
    if (ever, terminal) != (summary['successes'], summary['terminal_successes']):
        raise ValueError(f'Aggregated Aero score disagrees with its episodes: {path}')
    return dict(cases=len(seeds), held_30s=ever, holding_at_end=terminal,
                longest_hold_sec=max(row['longest_hold_sec'] for row in summary['episodes']))


def audit_route(root, stages, environment, priors, seeds, *, long):
    weights, result = {}, {}
    inputs = read(root/'inputs.json')
    if (inputs['environment'] != environment or inputs['heldout_seeds'] != seeds
            or inputs['backend'] != 'cpu' or inputs['trainer_sha256'] != digest(TRAINER)
            or inputs['evaluator_sha256'] != digest(EVALUATOR)):
        raise ValueError(f'Unexpected Aero reproduction inputs: {root}')
    for name, stage in stages.items():
        output = root/name if long else root
        original = stage.archive/'checkpoints/config.json'
        validate_run(stage, stage.archive, original)
        if inputs['stages'][name] != dict(historical_run=str(stage.archive), config_sha256=digest(original),
                                         parent=stage.parent, train_flags=stage.flags()):
            raise ValueError(f'Historical Aero recipe changed: {name}')
        panels, training, anchors = {}, {}, {}
        for arm in ARMS:
            folder = output/'training'/arm
            if not (folder/'completed_run.json').is_file():
                continue
            record = read(folder/'completed_run.json')
            parent = weights[stage.parent, arm, stages[stage.parent].budget] if stage.parent else None
            run = folder/record['run']
            if record['parent'] != str(parent):
                raise ValueError(f'Aero continuation used a different parent: {run}')
            expected = read(original)
            expected['residual_prior']['dataset_path'] = str(priors[arm])
            expected['residual_prior'].setdefault('blend_alpha', 1.0)
            config = output/f'{arm}_train_env.json'
            if read(config) != expected:
                raise ValueError(f'Aero training variant differs from its archived recipe: {run}')
            validate_run(stage, run, config)
            with (run/'metrics.csv').open() as csv_file:
                rows = list(csv.DictReader(csv_file))
            training[arm] = dict(steps=[int(row['num_steps']) for row in rows],
                                 train_horizon=stage.train_horizon,
                                 final_weight_sha256=policy_digest(checkpoint(run/'checkpoints', stage.budget)))
            weights[name, arm, 0] = parent
            for step in stage.points[1:]:
                weights[name, arm, step] = checkpoint(run/'checkpoints', step)
        weights[name, 'archived', 0] = (checkpoint(stages[stage.parent].archive/'checkpoints',
                                                   stages[stage.parent].budget) if stage.parent else None)
        for step in stage.points[1:]:
            weights[name, 'archived', step] = checkpoint(stage.archive/'checkpoints', step)
        for step in stage.points:
            for arm in METHODS:
                path = output/arm/str(step)
                if not (path/'summary.json').is_file():
                    continue
                key = name, arm, step
                if key not in weights:
                    raise ValueError(f'Aero replay is missing a verified training run: {path}')
                config = original if arm == 'archived' else output/f'{arm}_env.json'
                prior = priors['original' if arm == 'archived' else arm]
                if arm != 'archived':
                    expected = read(original)
                    expected['residual_prior']['dataset_path'] = str(prior)
                    if read(config) != expected:
                        raise ValueError(f'Aero evaluation variant differs from its archived recipe: {path}')
                panels[f'{arm}/{step}'] = verify_panel(path, config, prior, weights[key], seeds, environment, anchors)
        result[name] = dict(training=training, heldout=panels, expected_heldout=len(METHODS)*len(stage.points))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT/'verified_progress.json')
    args = parser.parse_args()
    routes = {}
    for environment, label, comparison in ((DIRECT, 'direct', 'direct_bridge_comparison'),
                                            (BASE, 'bridge', 'bridge_bridge_comparison'),
                                            (DIRECT, 'direct', 'direct_long_comparison')):
        root = OUTPUT/comparison
        inputs = read(root/'inputs.json')
        long = comparison == 'direct_long_comparison'
        stages = long_stages() if long else {'smoke': Stage(Path(inputs['stages']['smoke']['historical_run']), 2048, 64)}
        fit = OUTPUT/f'{label}_retarget/fit'
        _, priors = fit_priors(fit, environment)
        if digest(fit/'fit.json') != inputs['fit_sha256']:
            raise ValueError(f'Aero fit changed since reproduction started: {root}')
        seeds = list(range(69260, 69276) if long else range(69220, 69236))
        routes[comparison] = audit_route(root, stages, environment, priors, seeds, long=long)
    rows = [stage for route in routes.values() for stage in route.values()]
    counts = dict(verified_training=sum(len(row['training']) for row in rows),
                  expected_training=len(ARMS)*len(rows),
                  verified_heldout=sum(len(row['heldout']) for row in rows),
                  expected_heldout=sum(row['expected_heldout'] for row in rows))
    save(args.output, dict(**counts, routes=routes))
    print('Aero', counts, flush=True)


if __name__ == '__main__':
    main()
