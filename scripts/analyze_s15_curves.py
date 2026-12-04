"""Audit measured S15 learning curves without inventing convergence or samples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PRIMARY = "clean_sustained_post_event_success"


def recipe(config):
    """Only method-specific BC/data/action interfaces may differ in this plot."""
    fields = ("steps", "std", "learning_rate", "pad_shaping", "height_weight")
    shared = {key:config[key] for key in fields}
    shared["training"] = {key:config["s15"].get(key) for key in (
        "train_condition", "actor_lr", "critic_lr", "workspace_radius_m", "num_envs",
        "batch_size", "unroll_length", "num_minibatches", "num_updates_per_batch",
        "correction_bound_rad")}
    shared["acquisition_reward_variant"] = config.get("acquisition_reward_variant")
    shared["gravity_curriculum"] = config.get("gravity_curriculum")
    shared["correction_gate_variant"] = config.get("correction_gate_variant")
    shared["contact_failure_variant"] = config.get("contact_failure_variant")
    critic = config.get("critic_initialization_variant")
    shared["critic_initialization_variant"] = None if critic is None else {
        k:critic[k] for k in ("critic","actor_features","actor_mean","actor_exploration",
                             "reward_changed","physics_changed","source_sha256")}
    curriculum = config.get("curriculum")
    shared["curriculum"] = None if curriculum is None else {key:curriculum[key] for key in (
        "stage", "training_episode_steps", "evaluation_episode_steps", "prior_online_steps")}
    return shared


def curve_statistics(steps, rates, threshold=.75):
    steps, rates = np.asarray(steps, float), np.asarray(rates, float)
    if (steps.ndim != 1 or steps.shape != rates.shape or len(steps) < 2
            or not np.isfinite(steps).all() or not np.isfinite(rates).all()
            or steps[0] != 0 or not (np.diff(steps) > 0).all()
            or (rates < 0).any() or (rates > 1).any() or not 0 < threshold <= 1):
        raise ValueError("Require finite ordered measured rates and a zero-step baseline")
    hits = np.flatnonzero((rates[:-1] >= threshold) & (rates[1:] >= threshold))
    # Trapezoids summarize the measured curve; they are not extra evaluations.
    area = np.sum(np.diff(steps)*(rates[:-1]+rates[1:])/2)/steps[-1]
    best = int(np.argmax(rates))
    return dict(first=float(rates[0]), last=float(rates[-1]), max=float(rates[best]),
        best_step=int(steps[best]), normalized_auc=float(area),
        normalized_gain_auc=float(area-rates[0]), threshold=threshold,
        threshold_step=int(steps[hits[0]]) if len(hits) else None,
        threshold_confirmed_at=int(steps[hits[0]+1]) if len(hits) else None,
        reached_sustained_threshold=bool(len(hits)), budget=int(steps[-1]),
        threshold_rule="two consecutive scheduled evaluations; not mathematical convergence")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_curve(path, condition):
    summary = json.loads((path/"summary.json").read_text())
    config = json.loads((path/"run_config.json").read_text())
    if summary.get("status") != "completed":
        raise ValueError("Require a completed run")
    source = path/("metrics.csv" if condition == "nominal" else "robustness_metrics.csv")
    rows = list(csv.DictReader(source.open()))
    metric = "success30" if condition == "nominal" else PRIMARY
    steps, rates, cases = [], [], []
    hashes = {str(p):digest(p) for p in (path/"summary.json", path/"run_config.json", source)}
    for row in rows:
        step, rate = int(row["step"]), float(row[metric])
        episode_file = path/f"step_{step:09d}"/("episodes.json" if condition == "nominal" else "push960_episodes.json")
        episodes = json.loads(episode_file.read_text())
        seeds = [e["seed"] for e in episodes]
        if len(seeds) != len(set(seeds)) or not all(161000 <= s < 161032 for s in seeds):
            raise ValueError("This analyzer is for paired development seeds only")
        if any(type(e[metric]) is not bool for e in episodes):
            raise ValueError("Missing Boolean episode labels")
        measured = float(np.mean([e[metric] for e in episodes]))
        if abs(rate-measured) > 1e-12:
            raise ValueError("Metric disagrees with episode records")
        cases.append(seeds)
        steps.append(step)
        rates.append(rate)
        hashes[str(episode_file)] = digest(episode_file)
    if not steps or steps[-1] != summary["final_step"] or any(s != cases[0] for s in cases):
        raise ValueError("Incomplete curve or changed initial cases")
    return dict(run=path.name, method=config["method"], stage=config["s15"]["stage"],
        seed=config["seed"], condition=condition, metric=metric, steps=steps, rates=rates,
        case_seeds=cases[0], statistics=curve_statistics(steps, rates),
        model_sha256=config["model_sha256"], reference_sha256=config["reference_sha256"],
        shared_recipe=recipe(config), source_sha256=hashes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    curves = [read_curve(path, condition) for condition in ("nominal", "push960") for path in args.runs]
    for key in ("steps", "case_seeds", "stage", "model_sha256", "reference_sha256", "shared_recipe"):
        if any(c[key] != curves[0][key] for c in curves):
            raise ValueError("Incomparable curves: "+key)
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="development curves; no confirmatory inference", curves=curves,
        generator_sha256=digest(Path(__file__)), all_failures_retained=True)
    (args.output/"curves.json").write_text(json.dumps(result, indent=2)+"\n")
    rows = [dict(run=c["run"], method=c["method"], stage=c["stage"], seed=c["seed"],
        condition=c["condition"], metric=c["metric"], **c["statistics"]) for c in curves]
    with (args.output/"statistics.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    colors = dict(ppo="#257589", guided="#ad6240", residual="#577f40")
    for ax, condition in zip(axes, ("nominal", "push960")):
        for c in curves:
            if c["condition"] == condition:
                ax.plot(c["steps"], c["rates"], marker="o", color=colors[c["method"]],
                    label=c["run"])
        ax.set(title=condition, xlabel="Stage-specific PPO interactions", ylabel="Development success fraction",
            ylim=(-.03, 1.03))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(args.output/"learning_curves.png", dpi=160)
    plt.close(fig)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
