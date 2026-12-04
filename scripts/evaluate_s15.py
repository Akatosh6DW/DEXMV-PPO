"""Complete development re-evaluation of measured S15 checkpoints.

Raw base, zero-correction composition and trained correction are distinct modes;
the evaluator does not silently substitute one baseline for another.
"""

import argparse
import json
from pathlib import Path
import pickle

import jax
import numpy as np
from s15_controllers import (INITIALIZE, DisturbanceCorrection, evaluator,
                            load_parent, make_env, runner, zero_mean_copy)
from run_s14_job import event_metrics
from run_s15_acquisition_reward import AcquisitionReward
from s14_assets import model_assets
from s13_runtime import digest, write_csv, write_json


def development_seeds(start, count):
    if not (count > 0 and 161000 <= start < start+count <= 161032):
        raise ValueError("Development evaluator cannot access the held-out test set")
    return list(range(start, start+count))


def correction_class(config):
    gate = config.get("correction_gate_variant")
    if gate is None:
        return DisturbanceCorrection
    from run_s15_phase_correction import PhaseCorrection
    source = Path(__file__).with_name("run_s15_phase_correction.py")
    if (gate["name"] != "phase_open" or gate["onset_sec"] != 3.
            or gate["source_sha256"] != digest(source)):
        raise ValueError("Unsupported or changed correction gate")
    return PhaseCorrection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--steps", type=int, nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", choices=("nominal", "push960"), default=["nominal", "push960"])
    p.add_argument("--zero-branch", action="store_true")
    p.add_argument("--eval-start", type=int, default=161000)
    p.add_argument("--eval-count", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    seeds = development_seeds(args.eval_start, args.eval_count)
    cfg = json.loads((args.run/"run_config.json").read_text())
    corrector = correction_class(cfg)
    summary = json.loads((args.run/"summary.json").read_text())
    if summary["status"] != "completed" or any(s not in [r["step"] for r in summary["rows"]] for s in args.steps):
        p.error("Only completed runs and measured checkpoints are accepted")
    if args.zero_branch and cfg["s15"]["stage"] != "base":
        p.error("Zero-branch audit requires a standalone base")
    inp = Path(cfg["input"])
    if digest(inp/"model.xml") != cfg["model_sha256"] or digest(inp/"reference.npz") != cfg["reference_sha256"]:
        raise ValueError("Changed model/reference")
    if model_assets(inp/"model.xml") != cfg["s15"]["model_assets_sha256"]:
        raise ValueError("Changed model asset")
    for name in ("s15_controllers.py", "run_s05_job.py", "orca_s07_env.py", "orca_s06_env.py"):
        if digest(Path(__file__).with_name(name)) != cfg["source_sha256"][name]:
            raise ValueError("Changed policy/physics source: "+name)
    args.output.mkdir(parents=True, exist_ok=False)
    meta = dict(run=str(args.run), config_sha256=digest(args.run/"run_config.json"),
        checkpoint_steps=args.steps, conditions=args.conditions, seeds=seeds,
        mode="zero_branch" if args.zero_branch else cfg["s15"]["stage"],
        backend=jax.default_backend(), training_updates=0,
        source_sha256=digest(Path(__file__)), scope="development only, all episodes retained")
    write_json(args.output/"config.json", meta)
    rows = []
    arm = "residual" if cfg["method"] == "residual" else "pure"
    for step in args.steps:
        checkpoint = args.run/f"step_{step:09d}"/"params.pkl"
        params = pickle.loads(checkpoint.read_bytes())
        if not all(np.isfinite(v).all() for v in jax.tree_util.tree_leaves(params)):
            raise ValueError("Nonfinite checkpoint")
        for condition in args.conditions:
            env = make_env("S07", inp/"model.xml", arm, inp/"reference.npz", condition=condition,
                pad_shaping=cfg["pad_shaping"], height_weight=cfg["height_weight"])
            if "acquisition_reward_variant" in cfg:
                env = AcquisitionReward(env, cfg["acquisition_reward_variant"]["weight"])
            evaluation_params = params
            if args.zero_branch:
                env = corrector(env, params)
                _, fresh = INITIALIZE(env, 16002, .1)
                evaluation_params = zero_mean_copy(fresh)
            elif cfg["s15"]["stage"] == "adapt":
                parent_path = Path(cfg["s15"]["parent_checkpoint"])
                if digest(parent_path) != cfg["s15"]["parent_sha256"]:
                    raise ValueError("Changed frozen parent")
                parent, _ = load_parent(parent_path, inp, cfg["method"])
                env = corrector(env, parent)
            net, _ = INITIALIZE(env, 0, .1)
            initial, trace = jax.device_get(evaluator(env, net, seeds)(evaluation_params))
            if not np.isfinite(initial).all() or not all(np.isfinite(v).all() for v in trace.values()):
                raise FloatingPointError("Nonfinite evaluation")
            row, episodes = runner.summarize(trace, seeds)
            if condition == "push960":
                row.update(event_metrics(trace, episodes, condition))
            row.update(step=step, condition=condition, mode=meta["mode"], count=len(seeds))
            rows.append(row)
            directory = args.output/f"step_{step:09d}"/condition
            directory.mkdir(parents=True)
            write_json(directory/"episodes.json", episodes)
            np.savez_compressed(directory/"trajectories.npz", **trace)
            np.savez_compressed(directory/"initial_states.npz", qpos=initial, seeds=seeds)
            write_json(directory/"provenance.json", dict(checkpoint_sha256=digest(checkpoint),
                trajectory_sha256=digest(directory/"trajectories.npz")))
            keys = list(dict.fromkeys(k for r in rows for k in r))
            write_csv(args.output/"metrics.csv", [{k:r.get(k) for k in keys} for r in rows])
            print(json.dumps(row), flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows, training_updates=0))


if __name__ == "__main__":
    main()
