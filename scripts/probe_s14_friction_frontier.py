"""Measure frozen-parent competence at intermediate friction, before a curriculum."""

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
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, "run_s14_job.py", "run_s05_job.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    checkpoint = inp.parent / "train/residual_s7101/step_000061440/params.pkl"
    params = pickle.loads(checkpoint.read_bytes())
    seeds = list(range(141200, 141208))
    scales = (.9, .8, .7)
    write_json(args.output / "config.json", dict(seeds=seeds, scales=scales, horizon=800,
        checkpoint_sha256=digest(checkpoint), reference_sha256=digest(inp / "reference.npz"),
        model_sha256=digest(inp / "model.xml"), ppo_updates=0,
        purpose="Training difficulty diagnostic; not held-out evaluation"))
    rows = []
    for friction in scales:
        env = make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                       friction_override=friction, pad_shaping=2., height_weight=5.)
        net, _ = runner.initialize_matched(env, 0, .1)
        _, trace = jax.device_get(runner.evaluator(env, net, seeds)(params))
        assert all(np.isfinite(v).all() for v in trace.values())
        row, episodes = runner.summarize(trace, seeds)
        row.update(friction_scale=friction, active_steps=int(trace["active"].sum()))
        rows.append(row)
        write_json(args.output / f"friction_{friction}_episodes.json", episodes)
        np.savez_compressed(args.output / f"friction_{friction}_preview.npz", **{k:v[:1] for k,v in trace.items()})
        write_csv(args.output / "metrics.csv", rows)
        print(row, flush=True)
    write_json(args.output / "summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["active_steps"] for r in rows),
        scheduled_vectorized_transitions=len(scales)*len(seeds)*800))


if __name__ == "__main__":
    main()
