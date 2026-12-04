"""Common-step development comparisons across completed training repeats.

This does not freeze a method, read the held-out bank, or declare goal success.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from freeze_s14_selection import configuration, training_recipe
from summarize_s14_validation import CONDITIONS, PRIMARY, digest, paired_two_way


def read_runs(directories, controller="single"):
    if len(directories) < 3:
        raise ValueError("Complete all three prespecified repeats before summarizing")
    runs, configurations, recipes, hashes = [], [], [], {}
    for path in directories:
        summary_path = path/"summary.json"
        summary = json.loads(summary_path.read_text())
        if summary["status"] != "completed":
            raise ValueError("Incomplete repeat: " + str(path))
        _, config_path, config = configuration(path/"params.pkl")
        configurations.append(config)
        recipes.append(training_recipe(path, controller))
        files = [summary_path, config_path, *path.glob("*_config.json")]
        if controller == "latched_motion_v1":
            from s14_composite_provenance import validate_origin
            base_path = Path(config["motion_residual"]["base_checkpoint"])
            _, base_config_path, parent = configuration(base_path)
            training = json.loads((path/"s14_config.json").read_text())
            origin = validate_origin(path, config, training, base_path, parent)
            files.extend([base_path, base_config_path, Path(origin["initializer"])])
        steps = {}
        for directory in sorted(path.glob("step_*")):
            step = int(directory.name.removeprefix("step_"))
            if step > summary["final_step"]:
                raise ValueError("Checkpoint exceeds completed budget")
            files.append(directory/"params.pkl")
            steps[step] = {}
            for condition in CONDITIONS:
                source = directory/f"{condition}_episodes.json"
                episodes = json.loads(source.read_text())
                seeds = [row["seed"] for row in episodes]
                if len(seeds) != len(set(seeds)) or any(not 140000 <= seed < 140032 for seed in seeds):
                    raise ValueError("Expected paired development cases, never the held-out bank")
                for row in episodes:
                    for key in ("success30", PRIMARY):
                        if type(row[key]) is not bool:
                            raise ValueError("Missing or invalid measured success: " + key)
                steps[step][condition] = {row["seed"]: row for row in episodes}
                files.append(source)
        if not steps or min(steps) != 0 or max(steps) != summary["final_step"]:
            raise ValueError("Missing initial/final checkpoint")
        runs.append(dict(name=path.name, training_seed=config["seed"], steps=steps))
        hashes.update({str(p):digest(p) for p in files})
    normalized = [{k:v for k,v in c.items() if k not in ("output", "seed")} for c in configurations]
    if controller == "latched_motion_v1":
        # Each run has its own initializer path. validate_origin above proves
        # exact parent-copy content; do not ignore initialization differences.
        for config in normalized:
            config["checkpoint"] = "sha256:"+config["checkpoint_sha256"]
    if any(c != normalized[0] for c in normalized[1:]) or any(r != recipes[0] for r in recipes[1:]):
        raise ValueError("Different recipes or source snapshots cannot be pooled")
    if len({r["training_seed"] for r in runs}) != len(runs):
        raise ValueError("Repeated training seed")
    if any(set(r["steps"]) != set(runs[0]["steps"]) for r in runs):
        raise ValueError("Use common checkpoint steps, not per-run selected best points")
    for condition in CONDITIONS:
        base = runs[0]["steps"][0][condition]
        for run in runs:
            for step, data in run["steps"].items():
                if data[condition].keys() != base.keys():
                    raise ValueError("Mismatched development cases")
                if step == 0 and data[condition] != base:
                    raise ValueError("Initial evaluations differ; inspect before pooling")
    return runs, hashes


def summarize(runs):
    rows = []
    for condition in CONDITIONS:
        metrics = ["success30"] + ([PRIMARY] if condition == "push960" else [])
        baseline = runs[0]["steps"][0][condition]
        seeds = sorted(baseline)
        for step in sorted(runs[0]["steps"]):
            for metric in metrics:
                cases = [run["steps"][step][condition] for run in runs]
                comparison = paired_two_way([baseline[s][metric] for s in seeds],
                    [[case[s][metric] for s in seeds] for case in cases])
                rates = np.asarray(comparison["candidate_counts"])/len(seeds)
                rows.append(dict(condition=condition, step=step, metric=metric, **comparison,
                    min_repeat_rate=float(rates.min()), repeat_rate_std=float(rates.std(ddof=1)),
                    gained_seeds=[[s for s in seeds if case[s][metric] and not baseline[s][metric]] for case in cases],
                    lost_seeds=[[s for s in seeds if baseline[s][metric] and not case[s][metric]] for case in cases],
                    max_penetration_mm=[1000*max(e["penetration_m"] for e in case.values()) for case in cases],
                    peak_force_n=[max(e["peak_force_n"] for e in case.values()) for case in cases],
                    forbidden_counts=[sum(e["forbidden"] for e in case.values()) for case in cases]))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--controller", choices=("single", "latched_motion_v1"), default="single")
    args = p.parse_args()
    runs, hashes = read_runs(args.runs, args.controller)
    rows = summarize(runs)
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="Exploratory reused development cases; intervals are not confirmatory test evidence",
        training_seeds=[r["training_seed"] for r in runs], runs=[r["name"] for r in runs],
        input_sha256=hashes, source_sha256=digest(Path(__file__)), comparisons=rows,
        no_per_run_best_checkpoint_selection=True, held_out_opened=False, controller=args.controller)
    (args.output/"development_repeats.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.output/"development_repeats.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, condition in zip(axes.flat, CONDITIONS):
        metric = PRIMARY if condition == "push960" else "success30"
        selected = [r for r in rows if r["condition"] == condition and r["metric"] == metric]
        steps = [r["step"] for r in selected]
        for i, run in enumerate(runs):
            ax.plot(steps, [r["candidate_counts"][i]/r["n_cases"] for r in selected],
                    color="#888888", alpha=.55, linewidth=1)
        ax.plot(steps, [r["candidate_mean_rate"] for r in selected], color="#287c69", marker="o", label="Mean of all repeats")
        ax.axhline(selected[0]["baseline_rate"], color="#a34a31", linestyle="--", label="Frozen parent")
        ax.set(title=f"{condition}: {'sustained recovery/hold' if condition == 'push960' else 'success30'}",
               xlabel="Additional PPO interactions", ylabel="Development fraction", ylim=(-.02, 1.02))
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(args.output/"development_repeats.png", dpi=160)
    plt.close(fig)
    for row in rows:
        print(row["condition"], row["step"], row["metric"], row["candidate_counts"], row["mean_difference"])


if __name__ == "__main__":
    main()
