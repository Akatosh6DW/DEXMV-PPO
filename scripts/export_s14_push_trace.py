"""Replay a completed CPU development batch, verifying before exporting all traces.

The original evaluator and controller stay unchanged. Exact episode summaries
and every previously saved trajectory field must reproduce; otherwise no
completed export is written. This costs another evaluation, not PPO updates.
"""

import argparse
import json
from pathlib import Path
import pickle

import evaluate_s14 as evaluation
import jax
import mujoco
import numpy as np

from s13_runtime import digest, write_csv, write_json
from s14_assets import model_assets


def verify_replay(episodes, expected, trace, preview):
    if episodes != expected:
        raise ValueError("Full-batch episode records did not reproduce exactly")
    if set(trace) != set(preview):
        raise ValueError("Saved trajectory fields differ")
    if not trace or any(not np.isfinite(v).all() for v in trace.values()):
        raise ValueError("Empty or nonfinite replay")
    counts = {len(v) for v in preview.values()}
    if len(counts) != 1 or not 0 < next(iter(counts)) <= len(episodes):
        raise ValueError("Invalid saved preview count")
    for key, value in trace.items():
        if len(value) != len(episodes) or value.shape[1] != 800:
            raise ValueError("Incomplete batch or horizon: " + key)
        np.testing.assert_array_equal(value[:len(preview[key])], preview[key],
            err_msg="Original saved trajectory differs: " + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.evaluation
    config = json.loads((source/"config.json").read_text())
    if json.loads((source/"summary.json").read_text())["status"] != "completed":
        raise ValueError("Source evaluation is incomplete")
    if (config["backend"] != "cpu" or jax.default_backend() != "cpu"
            or config["horizon"] != 800 or not config["evaluation_only"]
            or config.get("feedback_ablation") or config.get("phase_guard")
            or config["method"] not in ("residual", "motion_residual")
            or config["conditions"].count("push960") != 1
            or not config["seeds"]
            or len(set(config["seeds"])) != len(config["seeds"])
            or any(not 140000 <= s < 140032 for s in config["seeds"])):
        raise ValueError("Expected an unmodified full-horizon CPU development policy evaluation")
    runtime = dict(jax_version=jax.__version__, mujoco_version=mujoco.__version__,
        numpy_version=np.__version__, jax_enable_x64=jax.config.jax_enable_x64,
        jax_pmap_shmap_merge=jax.config.jax_pmap_shmap_merge,
        jax_default_matmul_precision=jax.config.jax_default_matmul_precision)
    for key, value in runtime.items():
        if config[key] != value:
            raise ValueError("Runtime changed: " + key)
    scripts = Path(__file__).resolve().parent
    for name, sha in config["source_sha256"].items():
        if digest(scripts/name) != sha:
            raise ValueError("Recorded evaluation source changed: " + name)
    model, reference = Path(config["model"]), Path(config["reference"])
    checkpoint = Path(config["checkpoint"])
    for path, key in ((model, "model_sha256"), (reference, "reference_sha256"),
                      (checkpoint, "checkpoint_sha256")):
        if digest(path) != config[key]:
            raise ValueError("Input changed: " + key)
    if model_assets(model) != config["model_assets_sha256"]:
        raise ValueError("External model assets changed")
    params = pickle.loads(checkpoint.read_bytes())
    env = evaluation.make_env("S07", model, "residual", reference, condition="push960",
        pad_shaping=2., height_weight=5.)
    motion = config.get("motion_residual")
    if motion:
        if motion.get("gate_memory") != "episode_running_max":
            raise ValueError("Only the registered latched composite is supported")
        base_path = Path(motion["base_checkpoint"])
        if digest(base_path) != motion["base_checkpoint_sha256"]:
            raise ValueError("Composite parent changed")
        base = evaluation.load_base(base_path, model.parent)
        env = evaluation.latched_runner.LatchedMotionResidual(env, base)
    elif config["method"] != "residual":
        raise ValueError("Missing composite controller metadata")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"replay_started.json", dict(source=str(source), ppo_updates=0,
        expected_cases=len(config["seeds"]), exporter_sha256=digest(Path(__file__))))
    net, _ = evaluation.runner.initialize_matched(env, 0, .1)
    _, trace = jax.device_get(evaluation.runner.evaluator(env, net, config["seeds"])(params))
    row, episodes = evaluation.runner.summarize(trace, config["seeds"])
    row.update(evaluation.event_metrics(trace, episodes, "push960"), condition="push960")
    for episode in episodes:
        episode["clean_post_event_success"] = (episode["post_event_success"] and
            not episode["forbidden"] and episode["penetration_m"] <= .003)
    row["clean_post_event_success"] = float(np.mean([e["clean_post_event_success"] for e in episodes]))
    expected = json.loads((source/"push960_episodes.json").read_text())
    with np.load(source/"push960_preview.npz") as archive:
        preview = dict(archive)
    verify_replay(episodes, expected, trace, preview)
    if model_assets(model) != config["model_assets_sha256"]:
        raise ValueError("External assets changed during replay")
    write_json(args.output/"config.json", dict(config, conditions=["push960"],
        replay_source=str(source), replay_source_config_sha256=digest(source/"config.json"),
        exporter_sha256=digest(Path(__file__)), saved_cases=len(episodes),
        provenance_note="Original inference sources retained; export orchestration separately hashed"))
    write_json(args.output/"push960_episodes.json", episodes)
    np.savez_compressed(args.output/"push960_preview.npz", **trace)
    write_csv(args.output/"metrics.csv", [row])
    write_json(args.output/"summary.json", dict(status="completed", rows=[row],
        ppo_updates=0, active_control_steps=row["actual_eval_steps"],
        scheduled_vectorized_transitions=800*len(episodes),
        all_episode_records_exact=True, saved_preview_fields_exact=True,
        original_preview_cases=len(next(iter(preview.values()))),
        warning="Additional replay cost; only the originally saved preview can be checked at every step"))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
