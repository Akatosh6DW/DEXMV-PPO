"""Inspect actual state-dependent exploration, before any PPO update."""

import argparse
from pathlib import Path
import pickle
import shutil

import jax
import numpy as np

from run_s14_job import make_env, runner
from s13_runtime import digest, write_csv, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--condition", choices=("nominal", "friction60"), default="friction60")
    p.add_argument("--workspace-radius", type=float)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    env = make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                   condition=args.condition, pad_shaping=2., height_weight=5.)
    if args.workspace_radius is not None:
        from run_s14_workspace import WorkspaceTraining
        env = WorkspaceTraining(env, args.workspace_radius)
    net, _ = runner.initialize_matched(env, 0, .1)
    params = pickle.loads(args.checkpoint.read_bytes())
    dist = net.parametric_action_distribution

    @jax.jit
    def action(obs, key):
        logits = net.policy_network.apply(params[0], params[1], obs)
        distribution = dist.create_dist(logits)
        value = net.value_network.apply(params[0], params[2], obs)
        sampled = dist.postprocess(dist.sample_no_postprocessing(logits, key))
        return sampled, distribution.loc, distribution.scale, value

    reset, step = jax.jit(env.reset), jax.jit(env.step)
    records = []
    for seed in range(141000, 141000 + args.episodes):
        state = reset(jax.random.PRNGKey(seed))
        key = jax.random.PRNGKey(seed + 900000)
        for _ in range(160):
            key, subkey = jax.random.split(key)
            command, loc, scale, value = action(state.obs, subkey)
            obs = np.asarray(state.obs["state"])
            records.append(dict(seed=seed, step=int(state.info["step"]),
                std_mean=float(np.mean(scale)), std_max=float(np.max(scale)),
                latent_mean_max=float(np.max(np.abs(loc))), value=float(value),
                actor_abs_max=float(np.max(np.abs(obs))), actor_max_index=int(np.argmax(np.abs(obs))),
                critic_abs_max=float(np.max(np.abs(np.asarray(state.obs["privileged_state"])))),
                object_velocity_max=float(np.max(np.abs(obs[71:74]))),
                qvel_abs_max=float(np.max(np.abs(np.asarray(state.data.qvel)))),
                force_peak=float(state.metrics["substep_force_peak"]),
                penetration=float(state.metrics["substep_penetration"])))
            state = step(state, command)
            if bool(state.done):
                break
    write_csv(args.output / "sampling.csv", records)
    summary = dict(condition=args.condition, workspace_radius=args.workspace_radius,
        checkpoint_sha256=digest(args.checkpoint),
        source_sha256=digest(Path(__file__)), seeds=list(range(141000, 141000 + args.episodes)),
        valid_policy_calls=len(records), physics_substeps=10*len(records), training_updates=0,
        max_std=max(r["std_max"] for r in records),
        max_abs_actor_obs=max(r["actor_abs_max"] for r in records),
        max_abs_critic_obs=max(r["critic_abs_max"] for r in records),
        max_abs_value=max(abs(r["value"]) for r in records),
        worst_std_rows=sorted(records, key=lambda r:r["std_max"], reverse=True)[:8])
    write_json(args.output / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
