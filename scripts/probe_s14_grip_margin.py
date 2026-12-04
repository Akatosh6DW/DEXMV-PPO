"""Diagnostic constant grip offsets after acquisition, not a learned controller.

Every case starts from the original open hand and uses the unchanged video
reference. No event label or force direction enters the constant offset.
"""

import argparse
from pathlib import Path
import shutil

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import event_metrics, make_env, runner
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_csv, write_json


class GripOffset(wrapper.Wrapper):
    def __init__(self, env, offset):
        super().__init__(env)
        if abs(offset) >= .08:
            raise ValueError("Stay inside the original action range")
        self.offset = float(offset)
        # Flexion targets of middle, index and thumb; wrist/abduction unchanged.
        self.indices = np.array([8, 9, 11, 12, 15, 16])

    def step(self, state, action):
        delta = jp.zeros(17).at[jp.asarray(self.indices)].set(self.offset/.08)
        applied = jp.clip(action + jp.where(state.info["step"] >= 60, delta, 0), -1, 1)
        return self.env.step(state, applied)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offsets", nargs="+", type=float, default=[0., -.01, .005, .01, .02, .04])
    parser.add_argument("--eval-start", type=int, default=141900)
    parser.add_argument("--eval-count", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    seeds = list(range(args.eval_start, args.eval_start+args.eval_count))
    write_json(args.output/"config.json", dict(seeds=seeds, offsets_rad=args.offsets,
        condition="push960", activation_sec=3., force_direction_observed=False,
        model_sha256=digest(args.input/"model.xml"), reference_sha256=digest(args.input/"reference.npz"),
        source_sha256=digest(Path(__file__)), training_updates=0,
        scope="Restricted action feasibility; not a trained residual policy or a final test"))
    rows = []
    for offset in args.offsets:
        env = GripOffset(make_env("S07", args.input/"model.xml", "residual",
            args.input/"reference.npz", condition="push960", pad_shaping=2., height_weight=5.), offset)
        net, zero = runner.initialize_matched(env, 0, .1)
        _, trace = jax.device_get(runner.evaluator(env, net, seeds)(zero))
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Nonfinite probe")
        np.testing.assert_array_equal(trace["action"], 0.)
        # `action` is the zero network proposal; `requested_residual` is applied.
        expected = np.zeros((len(seeds), 60, 17))
        np.testing.assert_array_equal(trace["requested_residual"][:, :60], expected)
        row, episodes = runner.summarize(trace, seeds)
        row.update(event_metrics(trace, episodes, "push960"), offset_rad=offset)
        name = f"offset_{offset:+.4f}"
        write_json(args.output/f"{name}_episodes.json", episodes)
        np.savez_compressed(args.output/f"{name}_preview.npz", **{k:v[:1] for k,v in trace.items()})
        rows.append(row)
        write_csv(args.output/"metrics.csv", rows)
        print(row, flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["actual_eval_steps"] for r in rows),
        warning="All offsets reported, no post-hoc success criterion changes"))


if __name__ == "__main__":
    main()
