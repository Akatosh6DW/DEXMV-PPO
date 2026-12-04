"""Inventory observed S14 PPO interactions, without counting copied inputs.

This is not a wall-time or total-compute estimate. Partial runs contribute only
their largest recorded step; unlogged work and all evaluation costs are extra.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_run(directory):
    config_path = directory / "run_config.json"
    config = json.loads(config_path.read_text())
    if Path(config["output"]).absolute() != directory.absolute():
        raise ValueError("Copied or relocated configuration is not a new run: " + str(directory))
    files = [config_path, directory / "s14_config.json"]
    steps = [0]
    log = directory / "ppo_metrics.jsonl"
    if log.exists():
        # Do not read a partially written trailing line while training is live.
        raw = log.read_bytes()
        lines = raw.split(b"\n")[:-1]
        steps.extend(int(json.loads(line)["step"]) for line in lines if line.strip())
        files.append(log)
    metrics = directory / "metrics.csv"
    if metrics.exists():
        with metrics.open(newline="") as stream:
            steps.extend(int(row["step"]) for row in csv.DictReader(stream))
        files.append(metrics)
    summary_path = directory / "summary.json"
    complete = False
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        complete = summary["status"] == "completed"
        steps.append(int(summary["final_step"]))
        files.append(summary_path)
    recorded = max(steps)
    if min(steps) < 0:
        raise ValueError("Negative interaction count")
    if complete and recorded != int(summary["final_step"]):
        raise ValueError("Progress exceeds completed final step")
    # Completed counts can exceed requested budgets because PPO rounds batches.
    return dict(run=str(directory), model_sha256=config["model_sha256"],
        training_seed=config["seed"], planned_steps=int(config["steps"]),
        observed_steps=recorded,
        accounting_status="completed" if complete else "incomplete_or_live_lower_bound",
        parent_checkpoint_sha256=config.get("checkpoint_sha256"),
        evidence_sha256={str(path): digest(path) for path in files})


def inventory(root):
    records = [inspect_run(path.parent) for path in sorted(root.rglob("s14_config.json"))]
    by_model = {}
    for record in records:
        key = record["model_sha256"]
        group = by_model.setdefault(key, dict(completed_runs=0, incomplete_or_live_runs=0,
            completed_training_steps=0, incomplete_or_live_observed_steps=0))
        if record["accounting_status"] == "completed":
            group["completed_runs"] += 1
            group["completed_training_steps"] += record["observed_steps"]
        else:
            group["incomplete_or_live_runs"] += 1
            group["incomplete_or_live_observed_steps"] += record["observed_steps"]
    return dict(scope="S14 PPO training only; observed lower bound for incomplete runs",
        records=records, by_model_sha256=by_model,
        total_observed_steps=sum(r["observed_steps"] for r in records),
        exclusions=["Historical training before S14 and video/reference construction",
            "All evaluation, diagnostic search, rendering, compilation and unit tests",
            "Unlogged training after the last observed progress record",
            "Copied initialization configurations: not additional training"],
        source_sha256=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "training_cost.json").write_text(json.dumps(result, indent=2) + "\n")
    rows = [{k: v for k, v in r.items() if k != "evidence_sha256"} for r in result["records"]]
    if rows:
        with (args.output / "training_cost.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result["by_model_sha256"], indent=2))


if __name__ == "__main__":
    main()
