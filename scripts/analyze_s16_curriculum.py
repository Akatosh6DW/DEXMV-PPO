"""Join PPO curriculum and direct-control curves by cumulative interaction cost."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_s15_curves import digest, read_curve


def read_series(paths, label):
    rows, provenance = [], {}
    budget = 0
    for stage, path in enumerate(paths, 1):
        config = json.loads((path/"run_config.json").read_text())
        meta = config["geometry_curriculum"]
        if stage > 1 and meta["parent_sha256"] != digest(parent):
            raise ValueError(f"Changed stage checkpoint: {path}")
        nominal = read_curve(path, "nominal")
        push = read_curve(path, "push960")
        diagnostic = path/"stage_diagnostic.csv"
        short = list(csv.DictReader(diagnostic.open()))
        if (nominal["steps"] != push["steps"] or nominal["case_seeds"] != push["case_seeds"]
                or [int(r["step"]) for r in short] != nominal["steps"]
                or [int(r["cumulative_steps"]) for r in short] != [budget+s for s in nominal["steps"]]):
            raise ValueError(f"Inconsistent stage curves: {path}")
        for n, p, d in zip(nominal["rates"], push["rates"], short):
            rows.append(dict(series=label, stage=stage, run=path.name, training_reset=meta["reset_stage"],
                lower_fraction=meta["reset_fractions"][0], upper_fraction=meta["reset_fractions"][1],
                cumulative_steps=int(d["cumulative_steps"]), nominal_success=n, sustained_push=p,
                training_domain_short_hold=float(d["strict_one_second"])))
        budget += nominal["steps"][-1]
        if budget != meta["cumulative_online_budget"]:
            raise ValueError(f"Unexpected cumulative budget: {path}")
        parent = path/f"step_{nominal['steps'][-1]:09d}/params.pkl"
        provenance.update(nominal["source_sha256"])
        provenance.update(push["source_sha256"])
        provenance[str(diagnostic)] = digest(diagnostic)
    return rows, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, nargs=3, required=True)
    parser.add_argument("--open-control", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configs = [json.loads((p/"run_config.json").read_text()) for p in args.course + args.open_control]
    for field in ("seed", "std", "learning_rate", "pad_shaping", "height_weight", "eval_count", "eval_start",
                  "model_sha256", "reference_sha256"):
        if any(config[field] != configs[0][field] for config in configs[1:]):
            raise ValueError(f"Unmatched PPO configuration: {field}")
    course, first = read_series(args.course, "Curriculum")
    control, second = read_series(args.open_control, "Open-start control")
    if [r["cumulative_steps"] for r in course] != [r["cumulative_steps"] for r in control]:
        raise ValueError("Matched cumulative budgets required")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(course[0]))
        writer.writeheader()
        writer.writerows(course + control)
    (args.output/"provenance.json").write_text(json.dumps(dict(seeds=1,
        scope="paired S16 development; short diagnostic uses each stage's training reset",
        source_sha256={**first, **second, str(Path(__file__)): digest(Path(__file__))}), indent=2)+"\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
    for ax, metric, title in zip(axes, ("nominal_success", "sustained_push", "training_domain_short_hold"),
            ("Open start: normal grasp", "Open start: sustained push", "Training start: short hold")):
        for series, color, linestyle in ((course, "#1b786b", "-"), (control, "#6f4f8c", "--")):
            for stage in (1, 2, 3):
                phase = [r for r in series if r["stage"] == stage]
                ax.plot([r["cumulative_steps"] / 1000 for r in phase], [r[metric] for r in phase],
                        marker="o", color=color, linestyle=linestyle,
                        label=series[0]["series"] if stage == 1 else None)
        ax.set(title=title, xlabel="Cumulative interactions (thousands)", ylim=(-.05, 1.05))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Success fraction")
    axes[0].legend(loc="best", fontsize=8)
    fig.savefig(args.output/"curriculum.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
