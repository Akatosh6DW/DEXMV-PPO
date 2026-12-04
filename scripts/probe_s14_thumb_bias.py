"""Selected-case causal intervention on one residual target, without learning."""

import argparse
import math
from pathlib import Path
import shutil

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import event_metrics, make_env, runner
from run_s14_phase_guard import load_base
from mujoco_playground._src import wrapper
from s14_assets import model_assets
from s13_runtime import digest, write_csv, write_json


class ThumbBias(wrapper.Wrapper):
    def __init__(self, env, offset):
        super().__init__(env)
        if not math.isfinite(offset) or abs(offset) > .01:
            raise ValueError("Use a finite diagnostic offset within 0.01 rad")
        self.index = int(env.mj_model.actuator("right_t-cmc_actuator").id)
        self.delta = float(offset)/env.residual_bound

    def step(self, state, action):
        applied = action.at[self.index].add(self.delta)
        return self.env.step(state, jp.clip(applied, -1., 1.))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    params = load_base(args.checkpoint, args.input)
    seeds, offsets, conditions = list(range(140012, 140016)), [0., -.003, -.006], ["friction60", "push960"]
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output/Path(__file__).name)
    write_json(args.output/"config.json", dict(seeds=seeds, offsets_rad=offsets, conditions=conditions,
        intervention="constant thumb CMC action bias from start, clipped to original residual bounds",
        selected_development_case_bank=True, selection_reason="includes known failure 140015 and three neighbors",
        checkpoint_sha256=digest(args.checkpoint), model_sha256=digest(args.input/"model.xml"),
        reference_sha256=digest(args.input/"reference.npz"), model_assets_sha256=model_assets(args.input/"model.xml"),
        source_sha256=digest(Path(__file__)), backend=jax.default_backend(), horizon=800,
        ppo_updates=0, original_network_and_reference_unchanged=True,
        scope="Causal action diagnostic, not trained-policy performance or held-out generalization"))
    rows = []
    for offset in offsets:
        for condition in conditions:
            env = ThumbBias(make_env("S07", args.input/"model.xml", "residual", args.input/"reference.npz",
                condition=condition, pad_shaping=2., height_weight=5.), offset)
            net, _ = runner.initialize_matched(env, 0, .1)
            _, trace = jax.device_get(runner.evaluator(env, net, seeds)(params))
            if not all(np.isfinite(v).all() for v in trace.values()):
                raise FloatingPointError("Nonfinite causal diagnostic")
            row, episodes = runner.summarize(trace, seeds)
            row.update(event_metrics(trace, episodes, condition), condition=condition, offset_rad=offset)
            name = f"offset_{offset:+.4f}_{condition}"
            write_json(args.output/f"{name}_episodes.json", episodes)
            np.savez_compressed(args.output/f"{name}_preview.npz", **{k:v for k,v in trace.items()})
            rows.append(row)
            write_csv(args.output/"metrics.csv", rows)
            print(row, flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows,
        ppo_updates=0, active_control_steps=sum(r["actual_eval_steps"] for r in rows),
        scheduled_vectorized_transitions=len(rows)*len(seeds)*800))


if __name__ == "__main__":
    main()
