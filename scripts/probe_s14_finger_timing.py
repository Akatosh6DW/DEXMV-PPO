"""Change relative finger timing while keeping video poses and endpoints.

Each group follows the same source curve at t + shift*sin(pi*t/duration).
The bounded warp is monotone, so it never plays a finger trajectory backwards.
"""

import argparse
import itertools
from pathlib import Path
import shutil

import jax
import numpy as np

from run_s14_job import make_env, runner
from run_s14_workspace import WorkspaceTraining
from probe_s14_stochastic_competence import evaluator
from s13_runtime import digest, write_csv, write_json


def finger_timing(ctrl, time, opposing_shift, thumb_shift):
    out = np.asarray(ctrl).copy()
    duration = time[-1] - time[0]
    if duration <= 0 or np.any(np.diff(time) <= 0):
        raise ValueError("Reference times must increase")
    for columns, shift in ((range(7, 13), opposing_shift), (range(13, 17), thumb_shift)):
        if abs(shift)*np.pi >= duration:
            raise ValueError("The requested time warp is not monotone")
        warped = time + shift*np.sin(np.pi*(time-time[0])/duration)
        warped[[0, -1]] = time[[0, -1]]
        for column in columns:
            out[:, column] = np.interp(warped, time, ctrl[:, column])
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
    seeds = list(range(141100, 141104))
    shifts = list(itertools.product((0., .15, .3), (0., -.15, -.3)))
    write_json(args.output / "config.json", dict(seeds=seeds, shifts=shifts, horizon=160,
        reference_sha256=digest(inp / "reference.npz"), source_pose_curves_changed=False,
        residual_action="zero", training_updates=0,
        purpose="Relative contact-timing feasibility only, not final success statistics"))
    rows = []
    for opposing, thumb in shifts:
        label = f"opp{opposing}_thumb{thumb}"
        ctrl = finger_timing(original["ctrl"], original["time"], opposing, thumb)
        np.testing.assert_array_equal(ctrl[:, :7], original["ctrl"][:, :7])
        np.testing.assert_array_equal(ctrl[[0, -1]], original["ctrl"][[0, -1]])
        reference = args.output / f"reference_{label}.npz"
        np.savez_compressed(reference, **dict(original, ctrl=ctrl, finger_phase_shift_sec=[opposing, thumb],
            unsmoothed_reference_sha256=digest(inp / "reference.npz")))
        for condition in ("nominal", "friction60"):
            env = WorkspaceTraining(make_env("S07", inp / "model.xml", "residual", reference,
                condition=condition, pad_shaping=2., height_weight=5.))
            net, params = runner.initialize_matched(env, 0, .1)
            trace = jax.device_get(evaluator(env, net, seeds, True, horizon=160)(params))
            assert all(np.isfinite(v).all() for v in trace.values())
            np.testing.assert_array_equal(trace["action"], 0)
            np.savez_compressed(args.output / f"{label}_{condition}.npz", **trace)
            for i, seed in enumerate(seeds):
                released = trace["active"][i].astype(bool) & (trace["released"][i] > 0)
                depth = float(np.max(trace["substep_penetration"][i, released], initial=0))
                dirty = bool(np.any(trace["substep_forbidden"][i, released] > 0)) or depth > .003
                rows.append(dict(opposing_shift=opposing, thumb_shift=thumb, condition=condition,
                    seed=seed, clean=not dirty, hold_sec=float(trace["hold"][i].max()),
                    final_hold_sec=float(trace["hold"][i, -1]), active_steps=int(trace["active"][i].sum()),
                    max_depth=depth, reference_sha256=digest(reference)))
            write_csv(args.output / "episodes.csv", rows)
            print(label, condition, [(r["hold_sec"], r["clean"]) for r in rows[-4:]], flush=True)
    write_json(args.output / "summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["active_steps"] for r in rows),
        scheduled_vectorized_transitions=len(shifts)*2*4*160))


if __name__ == "__main__":
    main()
