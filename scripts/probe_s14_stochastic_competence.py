"""Paired exploration diagnostic: identical means, different sampling noise."""

import argparse
from pathlib import Path
import shutil

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import CONDITIONS, event_metrics, make_env, runner
from run_s14_phase_guard import load_base
from run_s14_workspace import WorkspaceTraining
from run_s09_bc_trust import with_std
from s13_runtime import digest, write_csv, write_json


def evaluator(env, net, seeds, deterministic, horizon=800):
    inference = runner.networks.make_inference_fn(net)
    def evaluate(params):
        policy = inference(params, deterministic=deterministic)
        def episode(seed):
            state = env.reset(jax.random.PRNGKey(seed))
            key = jax.random.PRNGKey(seed + 900000)
            def step(carry, _):
                state, alive, key = carry
                key, subkey = jax.random.split(key)
                action = policy(state.obs, subkey)[0]
                nxt = jax.lax.cond(alive, lambda s: env.step(s, action), lambda s: s, state)
                next_alive = alive & (nxt.done == 0)
                m = nxt.metrics
                trace = dict(active=alive, alive=next_alive, hold=jp.where(next_alive, m["pad_hold_sec"], 0),
                    broad_hold=m["hold_sec"], pad_pair=m["pad_pair"], released=m["released"],
                    substep_penetration=m["substep_penetration"], substep_forbidden=m["substep_forbidden"],
                    substep_force_peak=m["substep_force_peak"], requested_residual=nxt.info["requested_residual"],
                    workspace_escape=m["workspace_escape"], action=action, pad_audit=nxt.data.pad_audit,
                    qpos=nxt.data.qpos, qvel=nxt.data.qvel, ctrl=nxt.data.ctrl, mocap=nxt.data.mocap_pos,
                    cube_pos=env._cube_pos(nxt.data), spawn_pos=nxt.info["cube_spawn_pos"],
                    pad_potential=m["pad_potential"], reward=jp.where(alive, nxt.reward, 0))
                return (nxt, next_alive, key), trace
            return jax.lax.scan(step, (state, jp.bool_(True), key), None, length=horizon)[1]
        return jax.vmap(episode)(jp.asarray(seeds, jp.int32))
    return jax.jit(evaluate)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input", type=Path, default=runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--condition", choices=tuple(CONDITIONS), default="nominal")
    p.add_argument("--friction", type=float, default=.9)
    p.add_argument("--eval-start", type=int, default=141300)
    p.add_argument("--eval-count", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    inp = args.input
    checkpoint = args.checkpoint or inp.parent / "train/residual_s7101/step_000061440/params.pkl"
    env = WorkspaceTraining(make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
        condition=args.condition, friction_override=args.friction, pad_shaping=2., height_weight=5.))
    net, _ = runner.initialize_matched(env, 0, .1)
    params = load_base(checkpoint, inp)
    seeds = list(range(args.eval_start, args.eval_start+args.eval_count))
    write_json(args.output / "config.json", dict(seeds=seeds, friction=args.friction,
        condition=args.condition, model_sha256=digest(inp / "model.xml"), workspace_radius=.15,
        horizon=800, checkpoint_sha256=digest(checkpoint), mean_weights_changed=False,
        reference_sha256=digest(inp / "reference.npz"), training_updates=0,
        purpose="Training exploration diagnostic, NOT held-out policy performance"))
    sampled = evaluator(env, net, seeds, False)
    deterministic = evaluator(env, net, seeds, True)
    rows = []
    for label, parameters, evaluate in (("mean", params, deterministic),
            ("inherited_noise", params, sampled), ("std003", with_std(params, .03), sampled)):
        trace = jax.device_get(evaluate(parameters))
        assert all(np.isfinite(v).all() for v in trace.values())
        row, episodes = runner.summarize(trace, seeds)
        row.update(event_metrics(trace, episodes, args.condition))
        row.update(mode=label, active_steps=int(trace["active"].sum()))
        rows.append(row)
        write_json(args.output / f"{label}_episodes.json", episodes)
        np.savez_compressed(args.output / f"{label}_trace.npz", **trace)
        write_csv(args.output / "metrics.csv", rows)
        print(row, flush=True)
    write_json(args.output / "summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["active_steps"] for r in rows), scheduled_vectorized_transitions=3*len(seeds)*800))


if __name__ == "__main__":
    main()
