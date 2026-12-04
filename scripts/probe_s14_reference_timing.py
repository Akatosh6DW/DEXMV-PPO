"""Test prior playback speed on development states, without PPO or new videos."""

import argparse
import hashlib
from pathlib import Path
import shutil

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import make_env, runner
from orca_residual_controls import load_reference
from s13_runtime import digest, write_json, write_csv


def retime(env, reference, speed):
    if not .5 <= speed <= 1.5:
        raise ValueError("Playback speed outside the diagnostic range")
    controls, _ = load_reference(reference, env._lowers, env._uppers,
        env._config.initial_ctrl, env.dt*speed, 800, env._config.max_ctrl_delta)
    if speed == 1:
        np.testing.assert_array_equal(controls, env.reference_ctrl)
    env.reference_ctrl = jp.asarray(controls)
    return hashlib.sha256(controls.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    seeds = list(range(141100, 141104))
    speeds = (.7, .85, 1., 1.15, 1.3)
    write_json(args.output / "protocol.json", dict(seeds=seeds, speeds=speeds, horizon=160,
        conditions=["nominal", "friction60"], residual_action="zero", new_video=False,
        source_sha256=digest(Path(__file__)), reference_sha256=digest(inp / "reference.npz"),
        model_sha256=digest(inp / "model.xml"),
        scope="Prior timing diagnostic, NOT 30-second success or PPO policy performance"))
    records = []
    for speed in speeds:
        for condition in ("nominal", "friction60"):
            env = make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                           condition=condition, pad_shaping=2., height_weight=5.)
            control_hash = retime(env, inp / "reference.npz", speed)

            @jax.jit
            def evaluate():
                def episode(seed):
                    state = env.reset(jax.random.PRNGKey(seed))
                    def step(carry, _):
                        state, alive = carry
                        nxt = jax.lax.cond(alive, lambda s:env.step(s, jp.zeros(17)), lambda s:s, state)
                        m = nxt.metrics
                        released = alive & (m["released"] > 0)
                        row = dict(active=alive, alive=alive & (nxt.done == 0),
                            qpos=nxt.data.qpos, qvel=nxt.data.qvel, ctrl=nxt.data.ctrl,
                            mocap=nxt.data.mocap_pos, hold=jp.where(alive, m["pad_hold_sec"], 0),
                            forbidden=released & (m["substep_forbidden"] > 0),
                            depth=jp.where(released, m["substep_penetration"], 0),
                            force=jp.where(alive, m["substep_force_peak"], 0))
                        return (nxt, alive & (nxt.done == 0)), row
                    return jax.lax.scan(step, (state, jp.bool_(True)), None, length=160)[1]
                return jax.vmap(episode)(jp.asarray(seeds, jp.int32))

            trace = jax.device_get(evaluate())
            if not all(np.isfinite(x).all() for x in trace.values()):
                raise FloatingPointError("Nonfinite prior timing rollout")
            np.savez_compressed(args.output / f"speed_{speed}_{condition}.npz", **trace)
            for i, seed in enumerate(seeds):
                clean = not bool(trace["forbidden"][i].any()) and trace["depth"][i].max() <= .003
                row = dict(speed=speed, condition=condition, seed=seed, clean=clean,
                    best_hold_sec=float(trace["hold"][i].max()), final_hold_sec=float(trace["hold"][i,-1]),
                    alive=bool(trace["alive"][i,-1]), max_depth=float(trace["depth"][i].max()),
                    peak_force=float(trace["force"][i].max()), active_steps=int(trace["active"][i].sum()),
                    effective_reference_sha256=control_hash)
                records.append(row)
            write_csv(args.output / "episodes.csv", records)
            print(speed, condition, [(r["best_hold_sec"], r["clean"]) for r in records[-4:]], flush=True)
    write_json(args.output / "summary.json", dict(status="completed", episodes=len(records),
        active_control_steps=sum(r["active_steps"] for r in records),
        scheduled_vectorized_transitions=len(records)*160, ppo_updates=0))


if __name__ == "__main__":
    main()
