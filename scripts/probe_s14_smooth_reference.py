"""Endpoint-constrained temporal smoothing of the video-derived joint prior.

Solve ||q-q_video||^2 + strength*||D2 q||^2 with fixed endpoints, then enforce
the existing joint limits. This is prior preprocessing, not new video or PPO.
"""

import argparse
from pathlib import Path
import shutil

import jax
import jax.numpy as jp
import numpy as np
from scipy.linalg import solve

from run_s14_job import make_env, runner
from s13_runtime import digest, write_csv, write_json


def smooth_controls(ctrl, strength, low, high):
    ctrl = np.asarray(ctrl, dtype=np.float64)
    if strength < 0 or not np.isfinite(strength) or len(ctrl) < 3:
        raise ValueError("Need a nonnegative finite strength and at least three frames")
    d2 = np.diff(np.eye(len(ctrl)), n=2, axis=0)
    matrix = np.eye(len(ctrl)) + strength*d2.T@d2
    fixed, free = np.array([0, len(ctrl)-1]), np.arange(1, len(ctrl)-1)
    rhs = ctrl[free] - matrix[np.ix_(free, fixed)]@ctrl[fixed]
    out = ctrl.copy()
    out[free] = solve(matrix[np.ix_(free, free)], rhs, assume_a="pos")
    return np.clip(out, low, high)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    with np.load(inp / "reference.npz", allow_pickle=False) as packet:
        original = dict(packet)
    prototype = make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                         pad_shaping=2., height_weight=5.)
    seeds, strengths = list(range(141100, 141104)), (0., 1., 10., 100.)
    write_json(args.output / "protocol.json", dict(seeds=seeds, strengths=strengths, horizon=160,
        conditions=["nominal", "friction60"], residual_action="zero", new_video=False,
        source_sha256=digest(Path(__file__)), model_sha256=digest(inp / "model.xml"),
        reference_sha256=digest(inp / "reference.npz"),
        objective="endpoint constrained squared distance to source plus second-difference penalty",
        scope="Prior preprocessing feasibility only, NOT 30-second evaluation or PPO training"))
    records = []
    for strength in strengths:
        controls = smooth_controls(original["ctrl"], strength, prototype._lowers, prototype._uppers)
        np.testing.assert_array_equal(controls[[0,-1]], original["ctrl"][[0,-1]])
        reference = args.output / f"reference_lambda_{strength}.npz"
        np.savez_compressed(reference, **dict(original, ctrl=controls, smoothing_strength=strength,
            unsmoothed_reference_sha256=digest(inp / "reference.npz")))
        for condition in ("nominal", "friction60"):
            env = make_env("S07", inp / "model.xml", "residual", reference,
                           condition=condition, pad_shaping=2., height_weight=5.)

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
                raise FloatingPointError("Nonfinite smoothed reference rollout")
            np.savez_compressed(args.output / f"lambda_{strength}_{condition}.npz", **trace)
            for i, seed in enumerate(seeds):
                clean = not bool(trace["forbidden"][i].any()) and trace["depth"][i].max() <= .003
                records.append(dict(strength=strength, condition=condition, seed=seed, clean=bool(clean),
                    best_hold_sec=float(trace["hold"][i].max()), final_hold_sec=float(trace["hold"][i,-1]),
                    alive=bool(trace["alive"][i,-1]), max_depth=float(trace["depth"][i].max()),
                    peak_force=float(trace["force"][i].max()), active_steps=int(trace["active"][i].sum()),
                    reference_sha256=digest(reference),
                    max_frame_jump_rad=float(np.abs(np.diff(controls, axis=0)).max())))
            write_csv(args.output / "episodes.csv", records)
            print(strength, condition, [(r["best_hold_sec"], r["clean"]) for r in records[-4:]], flush=True)
    write_json(args.output / "summary.json", dict(status="completed", episodes=len(records),
        active_control_steps=sum(r["active_steps"] for r in records),
        scheduled_vectorized_transitions=len(records)*160, ppo_updates=0))


if __name__ == "__main__":
    main()
