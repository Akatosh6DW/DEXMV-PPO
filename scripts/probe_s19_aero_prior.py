"""Replay the historical six-axis Aero-Hand bridge in its original MJX task."""

from argparse import ArgumentParser
from hashlib import sha256
from inspect import getsourcefile
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND = ROOT/'Aero-Hand/sim_rl/mujoco_playground'
sys.path.insert(0, str(PLAYGROUND))

import jax
import jax.numpy as jp
from ml_collections import ConfigDict
import numpy as np

from mujoco_playground import registry


BASE = 'AeroCubeGraspV2ForceCapsuleBottlePalmQbrResidualPrior'


def checkpoint_digest(folder):
    digest = sha256()
    files = sorted(p for p in folder.rglob('*') if p.is_file())
    if not files:
        raise ValueError(f'No files found in checkpoint {folder}')
    for path in files:
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def restore_policy(folder):
    from brax.training import checkpoint as brax_checkpoint, networks
    from brax.training.agents.ppo import checkpoint, networks as ppo_networks

    folder = folder.resolve()
    saved = json.loads((folder/'ppo_network_config.json').read_text())
    kwargs = saved['network_factory_kwargs']
    # Historic Brax wrote a null optional mean initializer, which load_policy
    # in the installed version looks up as if it were a named initializer.
    if 'activation' in kwargs:
        kwargs['activation'] = networks.ACTIVATION[kwargs['activation']]
    for key, value in kwargs.items():
        if key.endswith('kernel_init_fn') and value is not None:
            kwargs[key] = networks.KERNEL_INITIALIZER[value]
    for key, size in saved['observation_size'].items():
        if isinstance(size, dict):
            saved['observation_size'][key] = tuple(size['shape'])
    network = brax_checkpoint.get_network(ConfigDict(saved), ppo_networks.make_ppo_networks)
    return ppo_networks.make_inference_fn(network)(checkpoint.load(folder), deterministic=True)


def summarize(trace, seed):
    successful = np.flatnonzero(trace[:, 3])
    return dict(seed=seed, actual_steps=int(trace[:, 0].sum()), released=bool(trace[:, 1].any()),
                longest_hold_sec=float(trace[:, 2].max()), success=bool(trace[-1, 3]),
                first_success_step=int(successful[0]+1) if len(successful) else None,
                lifted=bool(trace[:, 4].any()), three_finger_contact_sec=float(trace[:, 5].sum()),
                nonfinite_count=int(trace[:, 6].sum()))


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--environment', choices=(BASE, BASE+'AeroDirect'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    seeds = parser.add_mutually_exclusive_group(required=True)
    seeds.add_argument('--seed', type=int)
    seeds.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Need a positive rollout length')
    episode_seeds = [args.seed] if args.seeds is None else args.seeds
    if len(set(episode_seeds)) != len(episode_seeds):
        parser.error('Need distinct evaluation seeds')
    config = ConfigDict(json.loads(args.config.read_text()))
    config.residual_prior.dataset_path = str(args.prior.resolve())
    with np.load(args.prior, allow_pickle=False) as dataset:
        reference = dataset[config.residual_prior.ctrl_key]
    if reference.ndim != 2 or reference.shape[1] != 6 or not np.isfinite(reference).all():
        raise ValueError('The historical Aero hand prior must have finite six-axis controls')
    env = registry.load(args.environment, config=config)
    control_map = [env.mj_model.actuator(i).name for i in range(env.action_size)]
    if env.action_size != 6 or env._residual_prior_len != len(reference):
        raise ValueError('The archived environment did not bind the six-axis prior')
    policy, ppo_steps, checkpoint_hash = None, 0, None
    if args.checkpoint is not None:
        if not args.checkpoint.name.isdecimal():
            parser.error('Use the numbered checkpoint directory to bind the online step count')
        ppo_steps = int(args.checkpoint.name)
        checkpoint_hash = checkpoint_digest(args.checkpoint)
        policy = restore_policy(args.checkpoint)
    recipe = dict(environment=args.environment, backend=jax.default_backend(), seeds=episode_seeds,
                  steps=args.steps, prior_sha256=sha256(args.prior.read_bytes()).hexdigest(),
                  config_sha256=sha256(args.config.read_bytes()).hexdigest(),
                  xml_sha256=sha256(Path(env.xml_path).read_bytes()).hexdigest(),
                  dynamics_sha256=sha256(Path(getsourcefile(env.step)).read_bytes()).hexdigest(),
                  evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  actuators=control_map, prior_frames=len(reference),
                  hold_success_sec=float(config.reward_config.hold_success_sec),
                  control_period_sec=float(env.dt), online_ppo_steps=ppo_steps,
                  checkpoint_sha256=checkpoint_hash)
    if args.seed is not None:
        recipe['seed'] = args.seed
    recipe_path = args.output/'protocol.json'
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if recipe_path.exists():
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError(f'Replay parameters changed for {args.output}')
    else:
        if list(args.output.glob('trajectory*.npz')):
            raise ValueError(f'Replay without a bound protocol at {args.output}')
        save_json(recipe_path, recipe)
    print('BOUND', json.dumps(recipe), flush=True)

    @jax.jit
    def rollout(key):
        initial = env.reset(key)

        def advance(state):
            action = jp.zeros(6) if policy is None else policy(state.obs, key)[0]
            return env.step(state, action)

        def step(state, _):
            active = state.done == 0.
            state = jax.lax.cond(active, advance, lambda s: s, state)
            measurements = jp.stack((active, state.info['support_released'],
                state.info['stable_hold_steps']*env.dt, state.metrics['diagnostic/success'],
                active*state.metrics['diagnostic/lift_success'],
                active*state.metrics['diagnostic/contact_duration_sec'],
                active*state.metrics['diagnostic/nonfinite_state']))
            return state, measurements

        final, trace = jax.lax.scan(step, initial, None, length=args.steps)
        return initial.data.qpos, final.data.qpos, trace

    results = []
    for seed in episode_seeds:
        trace_name = 'trajectory.npz' if args.seed is not None else f'trajectory_{seed}.npz'
        path = args.output/trace_name
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                initial, final, trace = (data[key] for key in ('initial_qpos', 'final_qpos', 'trace'))
        else:
            initial, final, trace = jax.device_get(rollout(jax.random.PRNGKey(seed)))
        if (initial.shape != (env.mj_model.nq,) or final.shape != initial.shape
                or trace.shape != (args.steps, 7)):
            raise ValueError(f'Wrong Aero-Hand trajectory shape at seed {seed}')
        if not all(np.isfinite(a).all() for a in (initial, final, trace)):
            raise FloatingPointError(f'Nonfinite Aero-Hand state at seed {seed}')
        if not path.exists():
            temporary = path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, initial_qpos=initial, final_qpos=final, trace=trace)
            temporary.replace(path)
        results.append(summarize(trace, seed))
        print('DONE', json.dumps(results[-1]), flush=True)
    report = results[0] if args.seed is not None else dict(
        cases=len(results), successes=sum(row['first_success_step'] is not None for row in results),
        terminal_successes=sum(row['success'] for row in results), episodes=results)
    save_json(args.output/'summary.json', report)


if __name__ == '__main__':
    main()
