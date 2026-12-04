"""Bind completed training repeats before opening the registered held-out bank."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from summarize_s14_validation import digest
from s14_assets import model_assets


ROOT = Path(__file__).resolve().parents[1]
TEST_SEEDS = list(range(150000, 150064))


def audit_unused(root):
    checked = 0
    reserved = set(TEST_SEEDS)
    for path in root.rglob("*episodes.json"):
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError("Unrecognized episode file: " + str(path))
        if any(row["seed"] in reserved for row in rows):
            raise ValueError("Reserved test bank already used: " + str(path))
        checked += 1
    return checked


def configuration(checkpoint):
    directory = checkpoint.parent
    if not (directory/"run_config.json").exists():
        directory = directory.parent
    path = directory/"run_config.json"
    return directory, path, json.loads(path.read_text())


def training_recipe(directory, controller="single"):
    recipe = {}
    for path in sorted(directory.glob("*_config.json")):
        if path.name == "run_config.json":
            continue
        config = json.loads(path.read_text())
        if path.name == "s14_config.json":
            config.pop("argv", None)
        recipe[path.name] = config
    if "phase_guard_config.json" in recipe:
        raise ValueError("This validation registers single residual controllers, not composites")
    motion = recipe.get("motion_residual_config.json")
    if controller == "single" and motion is not None:
        raise ValueError("Composite validation requires explicit controller registration")
    if controller == "latched_motion_v1" and (motion is None or motion.get("gate_memory") != "episode_running_max"):
        raise ValueError("Expected the registered latched-motion recipe")
    if controller not in ("single", "latched_motion_v1"):
        raise ValueError("Unregistered controller")
    return recipe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--controller", choices=("single", "latched_motion_v1"), default="single")
    p.add_argument("--selection-rule", required=True,
                   help="Developer-only rule used to select the common method/budget/checkpoint")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len(args.checkpoints) < 3:
        p.error("At least three completed independent fine-tuning repeats are required")
    _, parent_config_path, parent = configuration(args.parent)
    parent_sha = digest(args.parent)
    records, configs, checkpoint_steps, recipes = [], [], [], []
    for checkpoint in args.checkpoints:
        directory, config_path, config = configuration(checkpoint)
        summary = json.loads((directory/"summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError("Training repeat is incomplete")
        step = (int(checkpoint.parent.name.removeprefix("step_"))
                if checkpoint.parent.name.startswith("step_") else summary["final_step"])
        if step > summary["final_step"]:
            raise ValueError("Checkpoint exceeds completed training budget")
        if args.controller == "latched_motion_v1" and step != summary["final_step"]:
            raise ValueError("The registered E20 comparison uses common final checkpoints")
        for key in ("method", "model_sha256", "reference_sha256", "actor_dim", "critic_dim"):
            if config[key] != parent[key]:
                raise ValueError("Parent/candidate interface mismatch: " + key)
        training = json.loads((directory/"s14_config.json").read_text())
        composite = None
        if args.controller == "latched_motion_v1":
            from s14_composite_provenance import validate_origin
            composite = validate_origin(directory, config, training, args.parent, parent)
        elif training["checkpoint_sha256"] != parent_sha:
            raise ValueError("Fine-tuning repeat used a different parent")
        records.append(dict(checkpoint=str(checkpoint.absolute()), checkpoint_sha256=digest(checkpoint),
            training_seed=config["seed"], selected_step=step, total_training_steps=summary["final_step"],
            run_config=str(config_path.absolute()), run_config_sha256=digest(config_path),
            training_config_sha256={str(path.absolute()):digest(path)
                                   for path in directory.glob("*_config.json")},
            composite_origin=composite))
        configs.append(config)
        checkpoint_steps.append(step)
        recipes.append(training_recipe(directory, args.controller))
    for key in ("steps", "learning_rate", "pad_shaping", "height_weight", "source_sha256"):
        if any(config[key] != configs[0][key] for config in configs[1:]):
            raise ValueError("Training repeats differ in a controlled setting: " + key)
    if any(recipe != recipes[0] for recipe in recipes[1:]):
        raise ValueError("Training repeats differ in auxiliary reward/environment/optimizer settings")
    if (len({r["training_seed"] for r in records}) != len(records)
            or len({r["checkpoint_sha256"] for r in records}) != len(records)
            or len(set(checkpoint_steps)) != 1):
        raise ValueError("Need distinct repeats and a common selected checkpoint step")
    protocol = ROOT/"docs/experiments/S14/contact_v2_validation_protocol.md"
    checked = audit_unused(ROOT/"artifacts/orca_benchmark_suite/S14")
    baseline = (dict(checkpoint=records[0]["composite_origin"]["zero_correction_checkpoint"],
        checkpoint_sha256=records[0]["composite_origin"]["zero_correction_checkpoint_sha256"],
        method="motion_residual", motion_residual=records[0]["composite_origin"]["metadata"],
        interpretation="Frozen parent in the same composite graph with a verified zero new branch")
        if args.controller == "latched_motion_v1" else
        dict(checkpoint=str(args.parent.absolute()), checkpoint_sha256=parent_sha,
             method="residual", motion_residual=None))
    result = dict(status="frozen_before_held_out", created_at=datetime.now(timezone.utc).isoformat(),
        controller=args.controller, baseline_evaluation=baseline,
        legacy_baseline_required=args.controller == "latched_motion_v1",
        selection_rule=args.selection_rule, model_sha256=parent["model_sha256"],
        model_assets_sha256=model_assets(parent["model"]),
        reference_sha256=parent["reference_sha256"], parent_checkpoint=str(args.parent.absolute()),
        parent_checkpoint_sha256=parent_sha, parent_config_sha256=digest(parent_config_path),
        test_seeds=TEST_SEEDS, candidates=records, existing_episode_files_audited=checked,
        protocol=str(protocol), protocol_sha256=digest(protocol),
        evaluation_source_sha256={path.name:digest(path) for path in (ROOT/"scripts").glob("*.py")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
