"""Paired development test of triple6 pushes under reduced friction."""

import argparse
import json
from pathlib import Path
import pickle

import jax
import numpy as np

from s15_controllers import INITIALIZE, DisturbanceCorrection, evaluator, load_parent, make_env, runner
from s15_disturbances import SCHEDULES, ScheduledDisturbance, multi_event_metrics, validate_schedule
from s15_parallel_native import parallel_evaluator
from s13_runtime import digest, write_csv, write_json
from s14_assets import model_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-start", type=int, default=170200)
    parser.add_argument("--eval-count", type=int, default=4)
    parser.add_argument("--force-n", type=float, default=6.)
    parser.add_argument("--adapt-step", type=int)
    parser.add_argument("--native-workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if not 170200 <= args.eval_start < args.eval_start + args.eval_count <= 170232:
        parser.error("Require the S16 compound development seed range")
    if (jax.default_backend() != "cpu" or jax.config.jax_default_matmul_precision != "highest"
            or jax.config.jax_pmap_shmap_merge):
        parser.error("Use the registered CPU precision settings")
    if not 6 <= args.force_n <= 9.6:
        parser.error("Use 6 to 9.6 N for the compound development force sweep")
    seeds = list(range(args.eval_start, args.eval_start + args.eval_count))
    pulses = validate_schedule(tuple((start, duration, tuple(x * args.force_n / 6 for x in force))
                                      for start, duration, force in SCHEDULES["triple6"]))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"config.json", dict(seeds=seeds, friction_scale=.6,
        schedule="three directions at 8, 16 and 24 s", force_n=args.force_n, pulses=pulses,
        adaptation_checkpoint_step=args.adapt_step, native_workers=args.native_workers,
        runs=[str(p) for p in args.run],
        source_sha256={name: digest(Path(__file__).with_name(name)) for name in
            (Path(__file__).name, "s15_controllers.py", "s15_disturbances.py", "s15_parallel_native.py")},
        scope="S16 development transfer to simultaneous friction and external pushes"))
    rows = []
    compiled = {}
    for run in args.run:
        config = json.loads((run/"run_config.json").read_text())
        summary = json.loads((run/"summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError(f"Incomplete policy run: {run}")
        metadata = config["s15"]
        inp = Path(config["input"])
        if (config["model_sha256"] != digest(inp/"model.xml")
                or config["reference_sha256"] != digest(inp/"reference.npz")
                or metadata["model_assets_sha256"] != model_assets(inp/"model.xml")):
            raise ValueError(f"Model or reference changed: {run}")
        if config.get("geometry_curriculum") or config.get("correction_gate_variant"):
            raise ValueError(f"This probe expects the unmodified S15 execution interface: {run}")
        for name in ("s15_controllers.py", "run_s05_job.py", "orca_s06_env.py", "orca_s07_env.py"):
            if digest(Path(__file__).with_name(name)) != config["source_sha256"][name]:
                raise ValueError(f"Policy or environment source changed: {name}")
        method = config["method"]
        arm = "residual" if method == "residual" else "pure"
        key = (inp, arm, config["pad_shaping"], config["height_weight"], metadata["parent_sha256"])
        if key not in compiled:
            cylinder = make_env("S07", inp/"model.xml", arm, inp/"reference.npz",
                condition="friction60", pad_shaping=config["pad_shaping"],
                height_weight=config["height_weight"])
            env = ScheduledDisturbance(cylinder, "triple6")
            env.pulses = cylinder.native.pulses = pulses
            if metadata["stage"] == "adapt":
                parent_path = Path(metadata["parent_checkpoint"])
                if digest(parent_path) != metadata["parent_sha256"]:
                    raise ValueError(f"Frozen parent changed: {run}")
                parent, _ = load_parent(parent_path, inp, method)
                env = DisturbanceCorrection(env, parent)
            net, _ = INITIALIZE(env, 0, .1)
            compiled[key] = parallel_evaluator(evaluator, env, net, seeds, args.native_workers)
        step = args.adapt_step if metadata["stage"] == "adapt" and args.adapt_step is not None else summary["final_step"]
        if step not in {row["step"] for row in summary["rows"]}:
            raise ValueError(f"Missing measured checkpoint {step}: {run}")
        checkpoint = run/f"step_{step:09d}/params.pkl"
        params = pickle.loads(checkpoint.read_bytes())
        initial, trace = jax.device_get(compiled[key](params))
        if not np.isfinite(initial).all() or not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError(f"Nonfinite compound push evaluation: {run}")
        row, episodes = runner.summarize(trace, seeds)
        row.update(multi_event_metrics(trace, episodes, pulses), method=method, stage=metadata["stage"],
            run=run.name, step=step, checkpoint_sha256=digest(checkpoint),
            random_timing_trained=bool(config.get("random_push")))
        target = args.output/run.name
        target.mkdir()
        schedule_name = f"friction60_triple{args.force_n:g}N".replace(".", "p")
        write_json(target/"config.json", dict(run=str(run), checkpoint=str(checkpoint),
            checkpoint_sha256=row["checkpoint_sha256"], input_config_sha256=digest(run/"run_config.json"),
            seeds=seeds, schedule=schedule_name, pulses=pulses, friction_scale=.6))
        write_json(target/"episodes.json", episodes)
        np.savez_compressed(target/"trajectories.npz", **trace)
        np.savez_compressed(target/"initial_states.npz", qpos=initial, seeds=seeds)
        write_json(target/"summary.json", dict(status="completed", rows=[row], training_updates=0))
        rows.append(row)
        write_csv(args.output/"metrics.csv", rows)
        print(json.dumps(row), flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows, training_updates=0))


if __name__ == "__main__":
    main()
