"""Recreate historical Aero PPO budgets and score common native held-out resets."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_s19_early_cube import wait_for_memory


ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND = ROOT / 'Aero-Hand/sim_rl/mujoco_playground'
TRAINER = PLAYGROUND / 'learning/train_jax_ppo.py'
EVALUATOR = ROOT / 'scripts/probe_s19_aero_prior.py'
BASE = 'AeroCubeGraspV2ForceCapsuleBottlePalmQbrResidualPrior'
DIRECT = BASE + 'AeroDirect'
ARMS = ('original', 'recovery')


@dataclass(frozen=True)
class Stage:
    archive: Path
    budget: int
    train_horizon: int
    learning_rate: float = 3e-4
    parent: str | None = None

    @property
    def points(self):
        return (0, self.budget) if self.budget == 2048 else (0, self.budget // 2, self.budget)

    def flags(self):
        short = self.budget == 2048
        hidden = '64,64' if short else '128,128'
        return dict(seed=1, num_timesteps=self.budget, episode_length=self.train_horizon,
                    num_evals=1 if short else 3, num_envs=32 if short else 128,
                    num_eval_envs=4 if short else 16, unroll_length=8 if short else 16,
                    num_minibatches=4, num_updates_per_batch=1 if short else 2,
                    batch_size=64 if short else 256, learning_rate=self.learning_rate,
                    entropy_cost=.01, policy_hidden_layer_sizes=hidden,
                    value_hidden_layer_sizes=hidden, num_videos=0, use_wandb='false')


def long_stages():
    logs = PLAYGROUND / 'logs'
    names = dict(D01='ep128_131k', D02='scale2p5_ep128_131k',
                 D03b='scale2p5_ep800_cont262k', D04='scale2p5_ep800_lr1e4_cont262k',
                 D05='loopfalse_ep800_lr1e4_cont262k')
    stages = {}
    for name, suffix in names.items():
        archive, = logs.glob(f'{DIRECT}-*-dexmv_aero_direct_{name}_{suffix}')
        continuation = name not in ('D01', 'D02')
        stages[name] = Stage(archive, 262144 if continuation else 131072,
                             800 if continuation else 128,
                             1e-4 if name in ('D04', 'D05') else 3e-4,
                             'D02' if continuation else None)
    return stages


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data, frozen=False):
    if frozen and path.exists():
        if read(path) != data:
            raise ValueError(f'Frozen protocol changed at {path}')
        return
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def checkpoint(root, step):
    return root / f'{step:012d}'


def validate_run(stage, run, config_path):
    with (run / 'metrics.csv').open() as file:
        rows = list(csv.DictReader(file))
    scores = [int(row['num_steps']) for row in rows]
    if scores != list(stage.points[1:] if stage.budget == 2048 else stage.points):
        raise ValueError(f'Unexpected native evaluation budgets in {run}: {scores}')
    if read(run / 'checkpoints/config.json') != read(config_path):
        raise ValueError(f'Training environment differs from the bound configuration: {run}')
    for step in stage.points[1:]:
        path = checkpoint(run / 'checkpoints', step)
        if not (path / '_CHECKPOINT_METADATA').is_file():
            raise ValueError(f'Missing completed checkpoint {path}')
        network = read(path / 'ppo_network_config.json')
        archived = checkpoint(stage.archive / 'checkpoints', step)
        if network != read(archived / 'ppo_network_config.json'):
            raise ValueError(f'Network or observation configuration changed at {path}')


def fit_priors(fit_dir, environment):
    fit = read(fit_dir / 'fit.json')
    if fit['environment'] != environment:
        raise ValueError('Video retarget fit belongs to a different Aero route')
    priors = {}
    for arm in ARMS:
        path = Path(read(fit_dir / f'{arm}_env.json')['residual_prior']['dataset_path'])
        if digest(path) != fit['modes'][arm]['reference_sha256']:
            raise ValueError(f'Prior does not match the frozen fit for {arm}')
        priors[arm] = path
    if digest(priors['original']) != fit['prior_sha256']:
        raise ValueError('Original prior does not match the label source')
    return fit, priors


def train(stage, environment, config, output, parent, minimum_memory=None):
    output.mkdir(parents=True, exist_ok=True)
    record = output / 'completed_run.json'
    if record.exists():
        run = output / read(record)['run']
    else:
        wait_for_memory(minimum_memory, 'Aero')
        args = dict(env_name=environment, env_config_json=config, suffix='S19_aero', **stage.flags())
        if parent is not None:
            args.update(load_checkpoint_path=parent, ignore_checkpoint_env_config='true')
        command = [sys.executable, '-u', str(TRAINER), *(f'--{k}={v}' for k, v in args.items())]
        env = dict(os.environ, PYTHONPATH=str(PLAYGROUND))
        old_runs = set((output / 'logs').glob('*'))
        print('TRAIN', json.dumps(command), flush=True)
        with (output / 'training.log').open('a', buffering=1) as log:
            subprocess.run(command, env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT,
                           check=True)
        run, = set((output / 'logs').glob('*')) - old_runs
        validate_run(stage, run, config)
        save(record, dict(run=str(run.relative_to(output)), parent=str(parent)))
    if read(record)['parent'] != str(parent):
        raise ValueError(f'Continuation parent changed at {output}')
    validate_run(stage, run, config)
    return run / 'checkpoints'


def evaluate(environment, config, prior, weights, output, seeds, horizon, minimum_memory=None):
    args = [sys.executable, '-u', str(EVALUATOR), '--environment', environment, '--config', str(config),
            '--prior', str(prior), '--output', str(output), '--steps', str(horizon), '--resume',
            '--seeds', *map(str, seeds)]
    if weights is not None:
        args += ['--checkpoint', str(weights)]
    if not (output/'summary.json').is_file():
        wait_for_memory(minimum_memory, 'Aero')
    subprocess.run(args, check=True)
    protocol = read(output / 'protocol.json')
    traces = read(output / 'summary.json')['episodes']
    if (protocol['seeds'] != seeds or protocol['steps'] != horizon
            or protocol['environment'] != environment or protocol['prior_sha256'] != digest(prior)
            or protocol['online_ppo_steps'] != (0 if weights is None else int(weights.name))
            or protocol['config_sha256'] != digest(config) or [r['seed'] for r in traces] != seeds
            or any(row['nonfinite_count'] for row in traces)):
        raise ValueError(f'Incomplete or inconsistent physical evaluation {output}')
    return traces


def compare(output, seeds, order, episodes, offset):
    checkpoints = {}
    reset_qpos = {}
    methods = (*ARMS, 'archived')
    for step in order:
        references = [output / arm / str(step) for arm in methods]
        for seed in seeds:
            initial_states = []
            for folder in references:
                with np.load(folder / f'trajectory_{seed}.npz', allow_pickle=False) as data:
                    initial_states.append(data['initial_qpos'])
            expected = reset_qpos.setdefault(seed, initial_states[0])
            for initial in initial_states:
                np.testing.assert_array_equal(expected, initial)
        original, recovery, historical = (
            [row['first_success_step'] is not None for row in episodes[arm, step]]
            for arm in methods)
        checkpoints[step] = dict(cumulative_online_steps=offset+step, original=sum(original),
                                 recovery=sum(recovery), archived=sum(historical),
                                 recovery_only=sum(r and not o for o, r in zip(original, recovery)),
                                 original_only=sum(o and not r for o, r in zip(original, recovery)),
                                 terminal={arm: sum(row['success'] for row in episodes[arm, step])
                                           for arm in methods},
                                 lifted={arm: sum(row['lifted'] for row in episodes[arm, step])
                                         for arm in methods})

    def curve(rates):
        sustained = next((offset+order[i] for i in range(len(order)-1)
                          if min(rates[i:i+2]) >= .75), None)
        auc = sum((b-a)*(x+y)/2 for a, b, x, y in zip(order, order[1:], rates, rates[1:])) / order[-1]
        return dict(normalized_auc=auc, confirmed_75pct_cumulative_steps=sustained)

    curves = {arm: curve([checkpoints[step][arm]/len(seeds) for step in order]) for arm in ARMS}
    terminal_curves = {arm: curve([checkpoints[step]['terminal'][arm]/len(seeds) for step in order])
                       for arm in ARMS}
    result = dict(metric='historical_full_hold_success', reset_qpos_equal=True,
                  heldout_resets=len(seeds), checkpoints=checkpoints, curves=curves,
                  terminal_curves=terminal_curves)
    save(output / 'comparison.json', result)
    print('PAIRED', output.name, json.dumps(result), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--short-archive', type=Path)
    mode.add_argument('--direct-long', action='store_true')
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit-archive', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int)
    args = parser.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    stages = long_stages() if args.direct_long else {'smoke': Stage(args.short_archive.resolve(), 2048, 64)}
    if args.direct_long:
        environment = DIRECT
    elif args.short_archive.name.startswith(DIRECT+'-'):
        environment = DIRECT
    elif args.short_archive.name.startswith(BASE+'-'):
        environment = BASE
    else:
        parser.error('Unrecognized historical route')
    configs = {name: stage.archive / 'checkpoints/config.json' for name, stage in stages.items()}
    for name, stage in stages.items():
        validate_run(stage, stage.archive, configs[name])
        print('ARCHIVED', name, json.dumps(stage.flags()), flush=True)
    if args.audit_archive:
        return
    if args.fit is None or args.output is None:
        parser.error('--fit and --output are needed for training')
    seeds = list(range(69260, 69276)) if args.direct_long else list(range(69220, 69236))
    fit, priors = fit_priors(args.fit, environment)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = next(iter(configs.values()))
    if args.direct_long:
        source, = (PLAYGROUND / 'logs').glob(f'{DIRECT}-*-dexmv_aero_direct_residual_smoke/checkpoints/config.json')
    if digest(source) != fit['config_sha256']:
        raise ValueError('Fit is unbound from the archived source environment')
    save(root / 'inputs.json', dict(
        environment=environment, heldout_seeds=seeds, backend=os.environ.get('JAX_PLATFORMS'),
        trainer_sha256=digest(TRAINER), evaluator_sha256=digest(EVALUATOR),
        fit_sha256=digest(args.fit / 'fit.json'),
        offline_fit_physics_steps={k: fit[k] for k in ('physics_steps_train', 'physics_steps_validation')},
        original_and_recovery_same_prior=digest(priors['original']) == digest(priors['recovery']),
        stages={name: dict(historical_run=str(stage.archive), config_sha256=digest(configs[name]),
                           parent=stage.parent, train_flags=stage.flags())
                for name, stage in stages.items()}), frozen=True)

    weights = {}
    for name, stage in stages.items():
        output = root / name if args.direct_long else root
        output.mkdir(exist_ok=True)
        original_config = configs[name]
        config = read(original_config)
        if digest(Path(config['residual_prior']['dataset_path'])) != digest(priors['original']):
            raise ValueError(f'Archived reference changed for {name}')
        horizon = config['episode_length']
        arm_configs = {}
        for arm, prior in priors.items():
            config['residual_prior']['dataset_path'] = str(prior)
            arm_configs[arm] = output / f'{arm}_env.json'
            save(arm_configs[arm], config, frozen=True)
        for arm in ARMS:
            # The archived routes apply the full reference when no blend is specified.
            # The current trainer merges overrides into registry defaults, and
            # Aero Direct now defaults to ten percent unless this is explicit.
            train_config = read(arm_configs[arm])
            train_config['residual_prior'].setdefault('blend_alpha', 1.0)
            train_config_path = output / f'{arm}_train_env.json'
            save(train_config_path, train_config, frozen=True)
            parent = None if stage.parent is None else weights[stage.parent, arm, stages[stage.parent].budget]
            calls = train(stage, environment, train_config_path, output / 'training' / arm, parent,
                          args.minimum_memory_kib)
            for step in stage.points[1:]:
                weights[name, arm, step] = checkpoint(calls, step)
            weights[name, arm, 0] = parent
        for step in stage.points:
            if step > 0:
                weight = checkpoint(stage.archive / 'checkpoints', step)
            elif stage.parent:
                previous = stages[stage.parent]
                weight = checkpoint(previous.archive / 'checkpoints', previous.budget)
            else:
                weight = None
            weights[name, 'archived', step] = weight
        episodes = {}
        for step in stage.points:
            for arm in (*ARMS, 'archived'):
                config_path = original_config if arm == 'archived' else arm_configs[arm]
                prior = priors['original' if arm == 'archived' else arm]
                episodes[arm, step] = evaluate(environment, config_path, prior, weights[name, arm, step],
                                               output / arm / str(step), seeds, horizon, args.minimum_memory_kib)
        offset = stages[stage.parent].budget if stage.parent else 0
        compare(output, seeds, stage.points, episodes, offset)


if __name__ == '__main__':
    main()
