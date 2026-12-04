"""Isolate wrist excursion from finger retargeting; no dynamics changes or PPO."""

import argparse
from pathlib import Path
import shutil

import jax
import numpy as np

from run_s14_job import make_env, runner
from run_s14_workspace import WorkspaceTraining
from probe_s14_stochastic_competence import evaluator
from s13_runtime import digest, write_csv, write_json


def wrist_controls(ctrl, gain):
    if not 0 <= gain <= 1:
        raise ValueError("Use a wrist excursion gain between zero and one")
    out = np.asarray(ctrl).copy()
    out[:, 0] = out[0, 0] + gain*(out[:, 0]-out[0, 0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, "probe_s14_stochastic_competence.py", "run_s14_job.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    with np.load(inp / "reference.npz", allow_pickle=False) as packet:
        original = dict(packet)
    seeds, gains = list(range(141100, 141104)), (1., .5, 0.)
    write_json(args.output / "config.json", dict(seeds=seeds, gains=gains, horizon=160,
        reference_sha256=digest(inp / "reference.npz"), initial_pose_changed=False,
        fingers_changed=False, residual_action="zero", training_updates=0,
        purpose="Isolated wrist-path diagnostic; not PPO or final success statistics"))
    rows = []
    for gain in gains:
        ctrl = wrist_controls(original["ctrl"], gain)
        np.testing.assert_array_equal(ctrl[:, 1:], original["ctrl"][:, 1:])
        np.testing.assert_array_equal(ctrl[[0, -1]], original["ctrl"][[0, -1]])
        reference = args.output / f"reference_wrist_{gain}.npz"
        np.savez_compressed(reference, **dict(original, ctrl=ctrl, wrist_reference_gain=gain,
            unsmoothed_reference_sha256=digest(inp / "reference.npz")))
        for condition in ("nominal", "friction60"):
            env = WorkspaceTraining(make_env("S07", inp / "model.xml", "residual", reference,
                condition=condition, pad_shaping=2., height_weight=5.))
            net, params = runner.initialize_matched(env, 0, .1)
            trace = jax.device_get(evaluator(env, net, seeds, True, horizon=160)(params))
            assert all(np.isfinite(v).all() for v in trace.values())
            np.testing.assert_array_equal(trace["action"], 0)
            np.savez_compressed(args.output / f"wrist_{gain}_{condition}.npz", **trace)
            for i, seed in enumerate(seeds):
                released = trace["active"][i].astype(bool) & (trace["released"][i] > 0)
                depth = float(np.max(trace["substep_penetration"][i, released], initial=0))
                dirty = bool(np.any(trace["substep_forbidden"][i, released] > 0)) or depth > .003
                rows.append(dict(gain=gain, condition=condition, seed=seed, clean=not dirty,
                    hold_sec=float(trace["hold"][i].max()), final_hold_sec=float(trace["hold"][i, -1]),
                    active_steps=int(trace["active"][i].sum()), max_depth=depth,
                    reference_sha256=digest(reference)))
            write_csv(args.output / "episodes.csv", rows)
            print(gain, condition, [(r["hold_sec"], r["clean"]) for r in rows[-4:]], flush=True)
    write_json(args.output / "summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["active_steps"] for r in rows), scheduled_vectorized_transitions=3*2*4*160))


if __name__ == "__main__":
    main()
