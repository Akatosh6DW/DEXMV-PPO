"""Isolate soft-contact creep at identical acquired states and fixed targets.

Solver variants are diagnostic model interventions, NOT policy improvements.
No checkpoint, reference, historical model, or success criterion is overwritten.
"""

import argparse
from pathlib import Path
import pickle
import shutil

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import make_env, runner
from s13_runtime import digest, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, "run_s14_job.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output/name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    checkpoint = inp.parent.parent / "S14/E07_curriculum90/step_000040960/params.pkl"
    params = pickle.loads(checkpoint.read_bytes())
    def fresh():
        return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                        pad_shaping=2., height_weight=5.)
    baseline = fresh()
    net, _ = runner.initialize_matched(baseline, 0, .1)
    policy = runner.networks.make_inference_fn(net)(params, deterministic=True)
    seeds = [140001, 140002, 140003]
    modes = [("original", 4., 0), ("impratio10", 10., 0), ("impratio40", 40., 0),
             ("noslip1", 4., 1), ("noslip3", 4., 3)]
    write_json(args.output/"config.json", dict(seeds=seeds, modes=modes,
        acquisition_steps=60, diagnostic_steps=400, control_dt=.05,
        policy_sha256=digest(checkpoint), model_sha256=digest(inp/"model.xml"),
        reference_sha256=digest(inp/"reference.npz"),
        purpose="Selected development grasp states; fixed-target contact-model audit, not performance",
        documentation="https://mujoco.readthedocs.io/en/3.5.0/modeling.html#preventing-slip"))

    @jax.jit
    def acquire(seed):
        state = baseline.reset(jax.random.PRNGKey(seed))
        def step(s, _):
            action = policy(s.obs, jax.random.PRNGKey(0))[0]
            return baseline.step(s, action), None
        return jax.lax.scan(step, state, None, length=60)[0]

    starts = [jax.device_get(acquire(seed)) for seed in seeds]
    for seed, state in zip(seeds, starts):
        if state.done or not state.metrics["pad_pair"]:
            raise ValueError(f"Selected diagnostic seed {seed} did not acquire a clean pad pair")
        np.savez_compressed(args.output/f"initial_{seed}.npz", qpos=state.data.qpos,
            qvel=state.data.qvel, ctrl=state.data.ctrl, integration_words=state.data.integration_words)
    rows = []
    for label, impratio, noslip in modes:
        env = fresh()
        assert env.mj_model.opt.impratio == 4. and env.mj_model.opt.noslip_iterations == 0
        env.mj_model.opt.impratio = impratio
        env.mj_model.opt.noslip_iterations = noslip

        @jax.jit
        def hold(state):
            action = (state.data.ctrl - env.next_base(state.info["step"])) / env.residual_bound
            def step(carry, _):
                state, alive = carry
                nxt = jax.lax.cond(alive, lambda s: env.step(s, action), lambda s:s, state)
                m = nxt.metrics
                return (nxt, alive & (nxt.done == 0)), dict(active=alive, z=m["cube_z"],
                    hold=m["pad_hold_sec"], depth=m["substep_penetration"],
                    forbidden=m["substep_forbidden"], force=m["substep_force_peak"], ctrl=nxt.data.ctrl)
            return jax.lax.scan(step, (state, jp.bool_(True)), None, length=400)[1]

        for seed, state in zip(seeds, starts):
            trace = jax.device_get(hold(state))
            assert all(np.isfinite(v).all() for v in trace.values())
            active = trace["active"].astype(bool)
            np.testing.assert_allclose(trace["ctrl"][active],
                np.broadcast_to(state.data.ctrl, trace["ctrl"][active].shape), atol=2e-7, rtol=0)
            np.savez_compressed(args.output/f"{label}_{seed}.npz", **trace)
            row = dict(mode=label, seed=seed, active_steps=int(active.sum()),
                final_z_change_mm=float((trace["z"][-1]-state.metrics["cube_z"])*1000),
                late_z_velocity_mm_s=float((trace["z"][-1]-trace["z"][199])*100) if active.all() else None,
                final_hold_sec=float(trace["hold"][-1]), max_depth_m=float(trace["depth"][active].max()),
                forbidden=bool(trace["forbidden"][active].any()), peak_force_n=float(trace["force"][active].max()))
            rows.append(row)
            print(row, flush=True)
            write_csv(args.output/"metrics.csv", rows)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows,
        acquisition_control_steps=60*len(seeds),
        active_diagnostic_steps=sum(r["active_steps"] for r in rows),
        interpretation="Model sensitivity at matched grasp states, no training or final policy claims"))


if __name__ == "__main__":
    main()
