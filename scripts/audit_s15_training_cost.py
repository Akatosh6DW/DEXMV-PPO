"""Observed S15 training ledger, never planned budgets or duplicated parents."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path


def inspect_run(directory, archived=False):
    evidence = {}
    def read(name):
        path = directory/name
        raw = path.read_bytes()
        evidence[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw.decode()
    config = json.loads(read("run_config.json"))
    variant = json.loads(read("s15_config.json"))
    if archived:
        interruption = json.loads(read("interruption.json"))
        if (Path(interruption["original_output"]).resolve() != Path(config["output"]).resolve()
                or Path(interruption["archive_output"]).resolve() != directory.resolve()
                or interruption.get("performance_selection") is not False
                or "exit_code" not in interruption or interruption["exit_code"] == 0
                or not interruption.get("reason", "").strip()):
            raise ValueError("Invalid interrupted-attempt provenance")
        for name in ("run_config.json", "s15_config.json"):
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != interruption["file_sha256"][name]:
                raise ValueError("Archived configuration changed")
    elif Path(config["output"]).resolve() != directory.resolve():
        raise ValueError("Copied or relocated configuration is not another training run")
    stage = variant["stage"]
    if stage not in ("collect", "base", "adapt"):
        raise ValueError("Unknown training stage")
    steps = [0]
    if (directory/"ppo_metrics.jsonl").exists():
        # An incomplete final JSONL line is not evidence of a completed update.
        lines = read("ppo_metrics.jsonl").split("\n")[:-1]
        steps.extend(int(json.loads(line)["step"]) for line in lines if line.strip())
    if (directory/"metrics.csv").exists():
        steps.extend(int(row["step"]) for row in csv.DictReader(io.StringIO(read("metrics.csv"))))
    status = "incomplete_or_live_lower_bound"
    if archived:
        status = "interrupted_lower_bound"
    if (directory/"summary.json").exists():
        summary = json.loads(read("summary.json"))
        if summary["status"] == "completed":
            steps.append(int(summary["final_step"]))
            if max(steps) != int(summary["final_step"]):
                raise ValueError("Recorded progress exceeds the completed checkpoint")
            status = "completed"
    if min(steps) < 0 or (stage == "collect" and max(steps) != 0):
        raise ValueError("Invalid online step accounting")
    bc_updates = 0
    if (directory/"bc_loss.json").exists():
        losses = json.loads(read("bc_loss.json"))
        bc_updates = max((int(row["step"]) for row in losses), default=0)
        if bc_updates < 0 or bc_updates > int(config["bc_updates"]):
            raise ValueError("Invalid BC update accounting")
    slots = 0
    for checkpoint in sorted(directory.glob("step_*")):
        for filename in ("episodes.json", "push960_episodes.json"):
            file = checkpoint/filename
            if file.exists():
                episodes = json.loads(read(file.relative_to(directory)))
                seeds = [e["seed"] for e in episodes]
                if len(seeds) != len(set(seeds)):
                    raise ValueError("Duplicate evaluation cases")
                slots += len(episodes)*800
    return dict(run=directory.name, stage=stage, method=config["method"],
        seed=config["seed"], status=status, planned_online_steps=int(config["steps"]),
        observed_online_steps=max(steps), observed_bc_updates=bc_updates,
        recorded_callback_control_slots=slots,
        dataset_sha256=config.get("dataset_sha256"),
        parent_checkpoint=variant.get("parent_checkpoint"),
        evidence_sha256=evidence)


def inventory(root):
    paths = list(root.glob("*/s15_config.json"))
    paths += list((root/"F01_registered").glob("*/s15_config.json"))
    records = []
    for path in sorted(paths):
        row = inspect_run(path.parent)
        row["cohort"] = "registered" if path.parent.parent.name == "F01_registered" else "development"
        records.append(row)
    for path in sorted((root/"F01_registered/interrupted_attempts").glob("*/s15_config.json")):
        row = inspect_run(path.parent, archived=True)
        row["cohort"] = "registered_interrupted"
        records.append(row)
    groups = {}
    for row in records:
        key = row["stage"]+":"+row["method"]
        group = groups.setdefault(key, dict(runs=0, completed_runs=0, observed_online_steps=0,
                                            observed_bc_updates=0, recorded_callback_control_slots=0))
        group["runs"] += 1
        group["completed_runs"] += row["status"] == "completed"
        for name in ("observed_online_steps", "observed_bc_updates", "recorded_callback_control_slots"):
            group[name] += row[name]
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), records=records, by_stage_method=groups,
        total_observed_online_steps=sum(r["observed_online_steps"] for r in records),
        total_observed_bc_updates=sum(r["observed_bc_updates"] for r in records),
        unique_dataset_sha256=sorted({r["dataset_sha256"] for r in records if r["dataset_sha256"]}),
        by_cohort={cohort:dict(runs=sum(r["cohort"] == cohort for r in records),
            observed_online_steps=sum(r["observed_online_steps"] for r in records if r["cohort"] == cohort),
            observed_bc_updates=sum(r["observed_bc_updates"] for r in records if r["cohort"] == cohort))
            for cohort in sorted({r["cohort"] for r in records})},
        interpretation="Development and registered training are labeled separately. A parent is counted once, not per child.",
        control_slot_warning="800 output slots per recorded episode, not active physics calls or training data.",
        exclusions=["Historical video/IK/calibration and training before S15",
            "Standalone evaluations, action searches, rendering, compilation and tests",
            "Unlogged or interrupted work after the last recorded step",
            "Runs without a written s15_config.json; initialization-only copies are not training"],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"training_cost.json").write_text(json.dumps(result, indent=2)+"\n")
    rows = [{k:v for k,v in r.items() if k != "evidence_sha256"} for r in result["records"]]
    if rows:
        with (args.output/"training_cost.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result["by_stage_method"], indent=2))


if __name__ == "__main__":
    main()
