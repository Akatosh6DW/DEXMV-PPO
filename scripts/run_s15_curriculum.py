"""No-video approach curriculum; evaluation always retains the 40s task."""

import argparse
import json
from pathlib import Path
import sys

import run_s15_acquisition_reward as shaped
from s15_controllers import load_parent
from s13_runtime import digest, write_json


def configure_training(kwargs, stage, parent=None):
    result = dict(kwargs)
    if stage not in ("approach", "transfer"):
        raise ValueError("Unknown curriculum stage")
    if (stage == "transfer") != (parent is not None):
        raise ValueError("Only transfer requires an approach checkpoint")
    # Brax EpisodeWrapper marks the time limit as truncation, not physical failure.
    result["episode_length"] = 40 if stage == "approach" else 800
    if parent is not None:
        result["restore_params"] = parent
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--curriculum-stage", choices=("approach", "transfer"), required=True)
    parser.add_argument("--curriculum-parent", type=Path)
    args, rest = parser.parse_known_args()
    def value(flag):
        return rest[rest.index(flag)+1]
    if value("--method") != "ppo" or value("--stage") != "base":
        parser.error("First curriculum diagnostic is no-video PPO base training")
    if (args.curriculum_stage == "transfer") != bool(args.curriculum_parent):
        parser.error("Transfer requires --curriculum-parent; approach must be fresh")
    parent, parent_steps = None, 0
    if args.curriculum_parent:
        parent, cfg = load_parent(args.curriculum_parent, Path(value("--input")), "ppo")
        parent_root = args.curriculum_parent.parent.parent
        prior = json.loads((parent_root/"curriculum_config.json").read_text())
        summary = json.loads((parent_root/"summary.json").read_text())
        if prior["stage"] != "approach" or summary["status"] != "completed":
            raise ValueError("Require a completed approach run")
        parent_steps = int(args.curriculum_parent.parent.name.removeprefix("step_"))
        if parent_steps != summary["final_step"]:
            raise ValueError("Use the predeclared final approach checkpoint")
        if cfg["acquisition_reward_variant"]["weight"] != 1.:
            raise ValueError("Curriculum requires acquisition weight 1")
    if "--acquisition-weight" in rest and float(value("--acquisition-weight")) != 1.:
        parser.error("Keep P03 reward weight unchanged")
    output = Path(value("--output"))
    original = shaped.job.runner.train.train

    def train(*values, **kwargs):
        configured = configure_training(kwargs, args.curriculum_stage, parent)
        meta = dict(stage=args.curriculum_stage, training_episode_steps=configured["episode_length"],
            evaluation_episode_steps=800, evaluation_unchanged=True,
            reference_actions_used=False, physics_changed=False, reward_same_as_P03=True,
            optimizer_reset=True, parent_checkpoint=str(args.curriculum_parent) if parent is not None else None,
            parent_sha256=digest(args.curriculum_parent) if parent is not None else None,
            prior_online_steps=parent_steps, stage_online_budget=int(value("--steps")),
            total_online_budget=parent_steps+int(value("--steps")),
            source_sha256=digest(Path(__file__)),
            role="development curriculum diagnostic; not a matched final comparison")
        write_json(output/"curriculum_config.json", meta)
        for name in ("run_config.json", "s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["curriculum"] = meta
            write_json(path, config)
        return original(*values, **configured)

    shaped.job.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        shaped.main()
    finally:
        shaped.job.runner.train.train = original


if __name__ == "__main__":
    main()
