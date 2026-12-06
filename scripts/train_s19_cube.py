"""Run matched cube PPO on a CPU with the historical Orca model and scoring."""

from argparse import ArgumentParser
import csv
from functools import partial
import json
from pathlib import Path
import pickle
import time

# The legacy runner sets up the in-tree MuJoCo Playground import path.
from run_orca_suite_job import DATASET, MODEL, RAW_REFERENCE, REFERENCE

import jax
import numpy as np
from mujoco_playground._src import wrapper

from orca_suite_env import BENCHMARKS
from prepare_hic_orca_object import digest
from s19_fixed_tasks import PAD_TASKS, SHAPE_TASKS, TASKS, disturbance_parent, fixed_env, fixed_evaluator, fixed_scores, physics_model_digest
from s19_ppo_resume import EpochStore, implementation
from train_orca_acquisition import initial_gate
from train_orca_comparison import network_factory
from train_orca_matched import dataset_arrays, fit_matched_bc, initialize_matched


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TASKS), default='cube')
    parser.add_argument('--method', choices=('pure', 'guided', 'residual'), required=True)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--raw-reference', type=Path, help='Original unrefined source for the historical scene')
    parser.add_argument('--variant', choices=('video', 'linear', 'unrefined'), default='video')
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--bc-updates', type=int, default=4000)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=21001)
    parser.add_argument('--steps', type=int, default=163_840)
    parser.add_argument('--checkpoint-interval', type=int, default=40_960)
    parser.add_argument('--eval-start', type=int, default=61_000)
    parser.add_argument('--eval-count', type=int, default=16)
    parser.add_argument('--std', type=float, default=.3)
    parser.add_argument('--learning-rate', type=float, default=.0003)
    parser.add_argument('--shaping', type=float, default=1.)
    parser.add_argument('--pad-shaping', type=float, default=2.)
    parser.add_argument('--height-weight', type=float, default=0.)
    parser.add_argument('--eval-benchmark', choices=tuple(BENCHMARKS), default='B0_nominal')
    parser.add_argument('--push-train', action='store_true')
    parser.add_argument('--base-checkpoint', type=Path, help='Train a separate correction PPO on a frozen PPO')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--record-training-time', action='store_true',
                        help='Save Brax rollout and PPO time separately for each completed training epoch.')
    parser.add_argument('--until-step', type=int, help='Save the full state and stop at this checkpoint')
    args = parser.parse_args()
    pad_task = args.task in PAD_TASKS
    batch_size = 32 if pad_task else 128
    batch_steps = batch_size * 4 * 20
    if (args.steps <= 0 or args.checkpoint_interval <= 0 or args.eval_count <= 0
            or args.checkpoint_interval % batch_steps or args.steps % args.checkpoint_interval):
        parser.error(f'Use whole {batch_steps}-step rollout batches and checkpoint intervals.')
    if args.base_checkpoint and not args.push_train:
        parser.error('Frozen-parent correction training requires --push-train.')
    if args.variant != 'video' and (args.method != 'residual' or pad_task):
        parser.error('Historical cube baselines use a residual policy.')
    if args.raw_reference and args.variant != 'unrefined':
        parser.error('Only the unrefined variant reads a raw reference.')
    if args.until_step is not None and (not 0 <= args.until_step <= args.steps
                                       or args.until_step % args.checkpoint_interval):
        parser.error('The stop step must be a checkpoint within the training budget.')

    jax.config.update('jax_pmap_shmap_merge', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    arm = 'residual' if args.method == 'residual' else 'pure'
    train_benchmark = 'B5_push' if args.push_train else 'B0_nominal'
    settings = dict(shaping=args.shaping, pad_shaping=args.pad_shaping, height_weight=args.height_weight,
                    variant=args.variant, raw_reference=args.raw_reference or RAW_REFERENCE)
    env = fixed_env(args.task, args.model, arm, args.reference, train_benchmark, **settings)
    eval_env = fixed_env(args.task, args.model, arm, args.reference, args.eval_benchmark,
                         audit=True, **settings)
    seeds = list(range(args.eval_start, args.eval_start + args.eval_count))
    run, implementation_sha = implementation()
    recipe = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()
              if name not in ('resume', 'until_step', 'record_training_time') and (name != 'raw_reference' or value is not None)}
    recipe.update(implementation_sha256=implementation_sha, model_sha256=digest(args.model),
                  reference_sha256=digest(args.reference))
    if args.task in SHAPE_TASKS:
        recipe['physics_model_sha256'] = physics_model_digest(args.task, env, args.model)
    if args.method == 'guided' and not args.base_checkpoint:
        recipe['dataset_sha256'] = digest(args.dataset)
    if args.raw_reference:
        recipe['raw_reference_sha256'] = digest(args.raw_reference)
    if args.base_checkpoint:
        recipe['base_checkpoint_sha256'] = digest(args.base_checkpoint)
    store = EpochStore(args.output/'ppo_state.pkl', recipe)
    prior = store.load() if args.resume and store.path.exists() else None
    if args.until_step == 0 and prior is not None and prior[1] > 0:
        raise ValueError('The run has already committed a trained checkpoint')
    metadata = args.output/'run_config.json'
    if args.resume and (not metadata.exists() or json.loads(metadata.read_text()).get('resume_recipe') != recipe):
        raise ValueError('Cannot resume an older run or a different recipe in place')
    meta = dict(recipe)
    meta.update(arm=arm, model_sha256=digest(args.model), reference_sha256=digest(args.reference),
                training_benchmark=train_benchmark, backend=jax.default_backend(),
                eval_seeds=seeds, initial_gate=initial_gate(eval_env, count=4),
                runner_sha256=digest(Path(__file__)), resume_recipe=recipe)
    net, params = initialize_matched(env, args.seed, args.std)
    if args.base_checkpoint:
        from run_s14_motion_residual import zero_mean_copy
        from s15_controllers import DisturbanceCorrection

        parent = disturbance_parent(args.base_checkpoint, args.model, args.reference, args.method, args.task)
        params = zero_mean_copy(params)
        env = DisturbanceCorrection(env, parent)
        eval_env = DisturbanceCorrection(eval_env, parent)
        meta['base_checkpoint_sha256'] = digest(args.base_checkpoint)
    elif args.method == 'guided' and prior is None:
        before = time.monotonic()
        if args.task == 'cylinder_raw':
            from orca_raw_can_bc import raw_dataset_arrays

            data = raw_dataset_arrays(args.dataset, digest(args.model), digest(args.reference), env.physics_backend)
        else:
            data = dataset_arrays(args.dataset, True, physics_model_digest(args.task, env, args.model),
                                  digest(args.reference), env.physics_backend)
        params, losses = fit_matched_bc(net, params, data, args.bc_updates, args.seed)
        meta.update(dataset_sha256=digest(args.dataset), bc_sec=time.monotonic()-before)
        (args.output / 'bc_loss.json').write_text(json.dumps(losses) + '\n')
    if not args.resume:
        metadata.write_text(json.dumps(meta, indent=2) + '\n')
    evaluate = fixed_evaluator(args.task, eval_env, net, seeds)
    metrics_file = args.output/'metrics.csv'
    if args.resume and metrics_file.exists():
        with metrics_file.open() as stream:
            rows = [dict(row, step=int(row['step']), clean_success30=float(row['clean_success30']))
                    for row in csv.DictReader(stream)]
    else:
        rows = []
    elapsed_before = float(rows[-1]['elapsed_sec']) if rows else 0.
    start_step = prior[1] if prior else 0
    expected_old = list(range(0, start_step+1, args.checkpoint_interval))
    existing = [row['step'] for row in rows]
    if existing not in (expected_old, expected_old[:-1]):
        raise ValueError('Metrics and durable PPO checkpoint disagree')

    class YieldAtCheckpoint(Exception):
        pass

    def callback(step, _, current):
        if rows and rows[-1]['step'] == step:
            return
        before = time.monotonic()
        canonical = jax.tree_util.tree_map(np.asarray, jax.device_get(current))
        initial, trace = jax.device_get(evaluate(canonical))
        if not np.isfinite(initial).all() or not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError('Nonfinite evaluation')
        row, episodes = fixed_scores(args.task, trace, eval_env, seeds)
        row.update(step=int(step), elapsed_sec=elapsed_before+time.monotonic()-started,
                   evaluation_sec=time.monotonic()-before)
        checkpoint = args.output / f'step_{int(step):09d}'
        checkpoint.mkdir(exist_ok=True)
        (checkpoint / 'params.pkl').write_bytes(pickle.dumps(canonical))
        (checkpoint / 'episodes.json').write_text(json.dumps(episodes, indent=2) + '\n')
        np.savez_compressed(checkpoint / 'initial_states.npz', seeds=seeds, qpos=initial)
        rows.append(row)
        temporary = metrics_file.with_suffix('.tmp')
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(metrics_file)
        print(json.dumps(row), flush=True)
        if step == args.until_step and step < args.steps:
            raise YieldAtCheckpoint

    previous_training_seconds = 0.

    def record_epoch_seconds(step, metrics):
        nonlocal previous_training_seconds
        if step == 0 or not args.record_training_time:
            return
        cumulative = float(metrics['training/walltime'])
        seconds = cumulative - previous_training_seconds
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f'Invalid Brax epoch timer at step {step}: {seconds}')
        # Brax resets the cumulative timer in each process, including on resume.
        previous_training_seconds = cumulative
        receipt = args.output / f'step_{step:09d}' / 'ppo_time.json'
        temporary = receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(end_step=step, epoch_training_seconds=seconds)) + '\n')
        temporary.replace(receipt)

    try:
        if args.until_step == 0:
            # Brax passes the restored normalizer, policy and value to the first callback.
            callback(0, None, params)
            return
        run(environment=env, num_timesteps=args.steps, num_envs=batch_size,
                num_eval_envs=len(seeds), episode_length=800, batch_size=batch_size,
                num_minibatches=4, unroll_length=20, num_updates_per_batch=4,
                num_resets_per_eval=0, learning_rate=args.learning_rate,
                entropy_cost=.0001 if pad_task else .001, discounting=.99, normalize_observations=False,
                reward_scaling=1, network_factory=network_factory,
                wrap_env_fn=partial(wrapper.wrap_for_brax_training, full_reset=True),
                seed=args.seed, num_evals=args.steps // args.checkpoint_interval + 1,
                run_evals=False, restore_params=params, restore_value_fn=True, policy_params_fn=callback,
                progress_fn=record_epoch_seconds,
                s19_restore=prior, s19_commit=store.save)
    except YieldAtCheckpoint:
        return
    steps = np.array([row['step'] for row in rows])
    if not np.array_equal(steps, np.arange(0, args.steps+1, args.checkpoint_interval)):
        raise RuntimeError(f'Expected regular checkpoints through {args.steps}, got {steps}')
    clean = np.array([row['clean_success30'] for row in rows])
    summary = dict(first=float(clean[0]), last=float(clean[-1]), max=float(clean.max()),
                   best_step=int(steps[clean.argmax()]), final_step=int(steps[-1]),
                   clean_auc=float(np.trapezoid(clean, steps) / steps[-1]),
                   elapsed_sec=elapsed_before+time.monotonic()-started, status='completed')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
