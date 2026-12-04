"""Summarize completed S14 pilots without using reserved test seeds."""

import argparse
import csv
import json
import math
from pathlib import Path


def optimizer_metric(row, name):
    # Brax's unroll logger prefixes both optimizer and episode buffers with
    # episode/. Epoch-level logging uses training/. Do not rename raw records.
    values = [float(row[prefix+name]) for prefix in ("training/", "episode/") if prefix+name in row]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Nonfinite optimizer metric: " + name)
    if len(set(values)) > 1:
        raise ValueError("Conflicting optimizer metric prefixes: " + name)
    return values[0] if values else None


def optimizer_series(rows, name):
    prefix = "episode/" if any("episode/"+name in row for row in rows) else "training/"
    points = [dict(step=int(row["step"]), value=optimizer_metric(row, name))
              for row in rows if prefix+name in row]
    return dict(source_prefix=prefix, points=sorted(points, key=lambda p: p["step"]),
                window="rolling unroll logger" if prefix == "episode/" else "epoch average")


def paired_counts(baseline, candidate):
    import numpy as np
    from scipy.stats import binomtest
    baseline, candidate = np.asarray(baseline, bool), np.asarray(candidate, bool)
    if baseline.shape != candidate.shape or baseline.ndim != 1 or not len(baseline):
        raise ValueError("Need equally sized nonempty paired outcomes")
    delta = candidate.astype(float) - baseline.astype(float)
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    rng = np.random.default_rng(140)
    bootstrap = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    return dict(n=len(delta), baseline_success=int(baseline.sum()), candidate_success=int(candidate.sum()),
        wins=wins, losses=losses, difference=float(delta.mean()),
        paired_bootstrap_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
        exact_discordance_p=float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.)


def paired_development(root, summary, baseline_run="E01_nominal_control"):
    for condition in ("nominal", "friction60", "push960", "mass200"):
        source = root / baseline_run / "step_000000000" / f"{condition}_episodes.json"
        if not source.is_file():
            raise ValueError("Missing explicit baseline episode file: " + str(source))
    results = []
    for name in summary:
        if name.startswith("smoke"):
            continue
        for condition in ("nominal", "friction60", "push960", "mass200"):
            base = root / baseline_run / "step_000000000" / f"{condition}_episodes.json"
            candidates = sorted((root/name).glob(f"step_*/{condition}_episodes.json"))
            if not base.exists() or not candidates:
                continue
            old = {e["seed"]: e for e in json.loads(base.read_text())}
            new = {e["seed"]: e for e in json.loads(candidates[-1].read_text())}
            if old.keys() != new.keys():
                raise ValueError("Paired evaluation seed mismatch")
            def outcome(e):
                return (e["post_event_success"] and not e["forbidden"] and e["penetration_m"] <= .003
                        if condition == "push960" else e["success30"])
            results.append(dict(run=name, condition=condition, candidate=str(candidates[-1]),
                metric="clean_post_event_success" if condition == "push960" else "success30",
                **paired_counts([outcome(old[s]) for s in sorted(old)], [outcome(new[s]) for s in sorted(old)])))
    return dict(scope="Exploratory development comparisons; repeated selection, one training seed. "
        "Intervals resample initial states only, not training runs; no confirmatory significance claim.",
        baseline=f"{baseline_run} step zero; same model, references may differ by documented run",
        comparisons=results)


def paired_start_to_finish(root, summary):
    comparisons = []
    for name in summary:
        if name.startswith("smoke"):
            continue
        for condition in summary[name]:
            sources = sorted((root/name).glob(f"step_*/{condition}_episodes.json"))
            if len(sources) < 2:
                continue
            before, after = [{e["seed"]: e for e in json.loads(p.read_text())}
                             for p in (sources[0], sources[-1])]
            if before.keys() != after.keys():
                raise ValueError("Within-run pairing requires identical initial seeds")
            def outcome(e):
                return (e["post_event_success"] and not e["forbidden"] and e["penetration_m"] <= .003
                        if condition == "push960" else e["success30"])
            keys = sorted(before)
            comparisons.append(dict(run=name, condition=condition,
                baseline=str(sources[0]), candidate=str(sources[-1]),
                metric="clean_post_event_success" if condition == "push960" else "success30",
                gained_seeds=[s for s in keys if not outcome(before[s]) and outcome(after[s])],
                lost_seeds=[s for s in keys if outcome(before[s]) and not outcome(after[s])],
                **paired_counts([outcome(before[s]) for s in keys], [outcome(after[s]) for s in keys])))
    return dict(scope="Development only; own step-zero controller versus final controller. "
        "Repeated selection and one training seed preclude a confirmatory significance claim.",
        comparisons=comparisons)


def analyze(root):
    records, summaries = [], {}
    for path in sorted(root.glob("*/robustness_metrics.csv")):
        if not (path.parent / "robustness_summary.json").exists():
            continue
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            source = path.parent / f"step_{int(row['step']):09d}" / f"{row['condition']}_episodes.json"
            episodes = json.loads(source.read_text())
            row["clean_post_event_success"] = sum(e["post_event_success"] and
                not e["forbidden"] and e["penetration_m"] <= .003 for e in episodes) / len(episodes)
            eligible = sum(e["pre_event_valid"] for e in episodes)
            row["eligible_count"] = eligible
            row["conditional_event_success"] = (sum(e["post_event_success"] for e in episodes)
                                                 / eligible if eligible else "")
            sustained = "clean_sustained_post_event_success"
            if all(sustained in e for e in episodes):
                row[sustained] = sum(e[sustained] for e in episodes) / len(episodes)
        summaries[path.parent.name] = {}
        for condition in sorted({r["condition"] for r in rows}):
            selected = [r for r in rows if r["condition"] == condition]
            selected.sort(key=lambda r: int(r["step"]))
            report = {}
            keys = ["success30", "pad_hold_sec", "post_event_success", "clean_post_event_success"]
            if all("clean_sustained_post_event_success" in r for r in selected):
                keys.append("clean_sustained_post_event_success")
            for key in keys:
                best = max(selected, key=lambda r: float(r[key]))
                report[key] = dict(first=float(selected[0][key]), last=float(selected[-1][key]),
                                   max=float(best[key]), best_step=int(best["step"]))
            report["last_contact_quality"] = {k: float(selected[-1][k]) for k in
                ("max_penetration_m", "forbidden_rate", "peak_force_n")}
            summaries[path.parent.name][condition] = report
        records.extend(dict(run=path.parent.name, **r) for r in rows)
    return records, summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("artifacts/orca_benchmark_suite/S14"))
    p.add_argument("--baseline-run", default="E01_nominal_control")
    args = p.parse_args()
    rows, summary = analyze(args.root)
    if not rows:
        raise ValueError("No completed runs")
    models = {json.loads((args.root/name/"run_config.json").read_text())["model_sha256"] for name in summary}
    if len(models) != 1:
        raise ValueError("Different contact models must use separate analysis roots")
    paired = paired_development(args.root, summary, args.baseline_run)
    out = args.root / "analysis"
    out.mkdir(exist_ok=True)
    (out / "development_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "paired_development.json").write_text(
        json.dumps(paired, indent=2) + "\n")
    (out / "paired_start_to_finish.json").write_text(
        json.dumps(paired_start_to_finish(args.root, summary), indent=2) + "\n")
    with (out / "development_curves.csv").open("w", newline="") as stream:
        # Later audits add diagnostics; blank cells mean unmeasured, not zero.
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conditions = ["nominal", "friction60", "push960", "mass200"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, condition in zip(axes.flat, conditions):
        metric = "clean_post_event_success" if condition == "push960" else "success30"
        for name in sorted(summary):
            if name.startswith("smoke"):
                continue
            values = [r for r in rows if r["run"] == name and r["condition"] == condition]
            ax.plot([int(r["step"]) for r in values], [float(r[metric]) for r in values],
                    marker="o", label=name)
        ax.set(title=f"{condition}: {metric}", xlabel="Additional PPO interactions",
               ylabel="Development fraction", ylim=(-.02, 1.02))
        ax.grid(alpha=.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", fontsize=8, ncol=2)
    fig.savefig(out / "development_curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    sustained = "clean_sustained_post_event_success"
    for name in sorted(summary):
        if name.startswith("smoke"):
            continue
        values = [r for r in rows if r["run"] == name and r["condition"] == "push960"
                  and sustained in r]
        if values:
            ax.plot([int(r["step"]) for r in values], [float(r[sustained]) for r in values],
                    marker="o", label=name)
    ax.set(title="Push: clean sustained success (development only)",
           xlabel="Additional PPO interactions", ylabel="Fraction of all initial states",
           ylim=(-.02, 1.02))
    ax.grid(alpha=.25)
    if ax.lines:
        ax.legend(fontsize=8)
    fig.savefig(out / "development_sustained_push.png", dpi=160)
    plt.close(fig)
    loss_rows, loss_series = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for name in sorted(summary):
        source = args.root / name / "ppo_metrics.jsonl"
        if name.startswith("smoke") or not source.exists():
            continue
        values = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        loss_rows.extend(dict(run=name, **v) for v in values)
        loss_series[name] = {}
        for ax, metric in zip(axes, ("policy_dist_mean_std", "kl_mean", "v_loss")):
            series = optimizer_series(values, metric)
            loss_series[name][metric] = series
            selected = [(v["step"], v["value"]) for v in series["points"]]
            if selected:
                ax.plot([step for step, _ in selected], [max(value, 1e-12) for _, value in selected],
                        marker="o", label=name)
            ax.set(title=metric, xlabel="PPO interactions", yscale="log")
            ax.grid(alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", fontsize=8, ncol=2)
    fig.savefig(out / "optimization_diagnostics.png", dpi=160)
    plt.close(fig)
    (out / "optimization_diagnostics.json").write_text(json.dumps(loss_rows, indent=2) + "\n")
    (out / "optimization_series.json").write_text(json.dumps(loss_series, indent=2) + "\n")
    for name, conditions in summary.items():
        print(name, json.dumps({k: v["success30"] for k, v in conditions.items()}))


if __name__ == "__main__":
    main()
