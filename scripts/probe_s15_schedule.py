"""Full-horizon development evaluation under explicitly registered force schedules."""

import argparse
import json
from pathlib import Path
import pickle

import jax
import numpy as np
from s15_controllers import INITIALIZE, DisturbanceCorrection, evaluator, load_parent, make_env, runner
from s15_disturbances import SCHEDULES, ScheduledDisturbance, multi_event_metrics
from s13_runtime import digest, write_csv, write_json
from evaluate_s15 import correction_class
from s14_assets import model_assets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--schedule", choices=tuple(SCHEDULES), required=True)
    p.add_argument("--eval-start", type=int, default=161000)
    p.add_argument("--eval-count", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not (161000 <= args.eval_start < args.eval_start+args.eval_count <= 161032):
        p.error("This probe must not use held-out cases")
    cfg = json.loads((args.run/"run_config.json").read_text())
    summary = json.loads((args.run/"summary.json").read_text())
    if summary["status"] != "completed" or args.step > summary["final_step"]:
        p.error("Require a completed, measured run checkpoint")
    inp = Path(cfg["input"])
    if digest(inp/"model.xml") != cfg["model_sha256"] or digest(inp/"reference.npz") != cfg["reference_sha256"]:
        raise ValueError("Changed model/reference")
    if model_assets(inp/"model.xml") != cfg["s15"]["model_assets_sha256"]:
        raise ValueError("Changed model asset")
    for name in ("s15_controllers.py", "run_s05_job.py", "orca_s07_env.py", "orca_s06_env.py"):
        if digest(Path(__file__).with_name(name)) != cfg["source_sha256"][name]:
            raise ValueError("Changed policy/physics source: "+name)
    checkpoint = args.run/f"step_{args.step:09d}"/"params.pkl"
    params = pickle.loads(checkpoint.read_bytes())
    arm = "residual" if cfg["method"] == "residual" else "pure"
    env = ScheduledDisturbance(make_env("S07", inp/"model.xml", arm, inp/"reference.npz",
        pad_shaping=cfg["pad_shaping"], height_weight=cfg["height_weight"]), args.schedule)
    if cfg["s15"]["stage"] == "adapt":
        base_path = Path(cfg["s15"]["parent_checkpoint"])
        if digest(base_path) != cfg["s15"]["parent_sha256"]:
            raise ValueError("Changed frozen parent")
        base, _ = load_parent(base_path, inp, cfg["method"])
        env = correction_class(cfg)(env, base)
    net, _ = INITIALIZE(env, 0, .1)
    seeds = list(range(args.eval_start, args.eval_start+args.eval_count))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"config.json", dict(run=str(args.run), checkpoint=str(checkpoint),
        checkpoint_sha256=digest(checkpoint), input_config_sha256=digest(args.run/"run_config.json"),
        schedule=args.schedule, pulses=SCHEDULES[args.schedule], seeds=seeds,
        correction_gate_variant=cfg.get("correction_gate_variant"),
        backend=jax.default_backend(), source_sha256={name:digest(Path(__file__).with_name(name))
            for name in ("s15_disturbances.py", "s15_controllers.py", "probe_s15_schedule.py")},
        role="development complexity/feasibility probe, not new training"))
    initial, trace = jax.device_get(evaluator(env, net, seeds)(params))
    if not all(np.isfinite(v).all() for v in trace.values()):
        raise FloatingPointError("Nonfinite schedule evaluation")
    row, episodes = runner.summarize(trace, seeds)
    row.update(multi_event_metrics(trace, episodes, SCHEDULES[args.schedule]))
    write_csv(args.output/"metrics.csv", [row])
    write_json(args.output/"episodes.json", episodes)
    np.savez_compressed(args.output/"trajectories.npz", **trace)
    np.savez_compressed(args.output/"initial_states.npz", qpos=initial, seeds=seeds)
    write_json(args.output/"summary.json", dict(status="completed", rows=[row], training_updates=0))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
