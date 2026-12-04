"""Separate policy training gains from the effect of live residual feedback."""

import argparse
import json
from pathlib import Path

from analyze_s14 import paired_counts
from s13_runtime import digest, write_csv, write_json
from summarize_s14_validation import validate_runtime


def validate_pairing(config, selected_condition=None):
    if len(config) != 3:
        raise ValueError("Need initial, trained and frozen evaluations")
    if selected_condition not in (None, "push960"):
        raise ValueError("Only the registered push condition may be selected")
    for key in ("model_sha256", "reference_sha256", "model_assets_sha256", "seeds",
                "horizon", "backend", "motion_residual"):
        if any(c.get(key) != config[0].get(key) for c in config[1:]):
            raise ValueError("Not paired: " + key)
    if selected_condition is None:
        if any(c.get("conditions") != config[0].get("conditions") for c in config[1:]):
            raise ValueError("Not paired: conditions")
    elif any(c.get("conditions", []).count(selected_condition) != 1 for c in config):
        raise ValueError("Selected condition is missing or duplicated")
    for candidate in config:
        validate_runtime(config[0], candidate)
        if candidate.get("phase_guard") is not None:
            raise ValueError("Phase-guard transfers are not a matched feedback ablation")
    motion = config[0].get("motion_residual") is not None
    expected = (["motion_residual", "motion_residual", "frozen_feedback_motion_residual"]
                if motion else ["residual", "residual", "frozen_feedback_residual"])
    if [c.get("method") for c in config] != expected:
        raise ValueError("Unexpected controller roles")
    if not config[1].get("checkpoint_sha256") or config[1]["checkpoint_sha256"] != config[2].get("checkpoint_sha256"):
        raise ValueError("Feedback ablation must use identical learned weights")
    if config[0].get("feedback_ablation") or config[1].get("feedback_ablation") or not config[2].get("feedback_ablation"):
        raise ValueError("Only the third controller may disable feedback")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--condition", choices=("push960",),
        help="Explicitly select push data from otherwise paired multi-condition evaluations")
    args = p.parse_args()
    paths = [args.initial, args.trained, args.frozen]
    config = [json.loads((path/"config.json").read_text()) for path in paths]
    for path in paths:
        if json.loads((path/"summary.json").read_text())["status"] != "completed":
            raise ValueError("Incomplete evaluation: " + str(path))
    validate_pairing(config, args.condition)
    if args.condition is None and config[0]["conditions"] != ["push960"]:
        raise ValueError("This report expects the isolated push evaluation")
    episode_lists = [json.loads((path/"push960_episodes.json").read_text()) for path in paths]
    episodes = [{e["seed"]:e for e in rows} for rows in episode_lists]
    if any(len(rows) != len(index) for rows, index in zip(episode_lists, episodes)):
        raise ValueError("Duplicate episode seeds")
    if any(sorted(e) != config[0]["seeds"] for e in episodes):
        raise ValueError("Missing or mismatched episode seeds")
    metrics = ("success30", "post_event_success", "clean_sustained_post_event_success",
               "clean_sustained_recovery")
    freeze_sec = config[2]["freeze_residual_after_sec"]
    labels = ["Initial policy", "Trained policy", f"Trained, frozen at {freeze_sec:g} s"]
    rows = [dict(label=label, n=len(e), **{m:sum(v[m] for v in e.values()) for m in metrics},
                 forbidden_count=sum(v["forbidden"] for v in e.values()),
                 max_penetration_mm=1000*max(v["penetration_m"] for v in e.values()),
                 peak_force_n=max(v["peak_force_n"] for v in e.values()))
            for label, e in zip(labels, episodes)]
    comparisons = []
    for baseline, effect in ((0, "training effect"), (2, "live feedback effect")):
        for metric in metrics:
            a, b = episodes[baseline], episodes[1]
            seeds = config[0]["seeds"]
            comparisons.append(dict(effect=effect, metric=metric,
                gained_seeds=[s for s in seeds if not a[s][metric] and b[s][metric]],
                lost_seeds=[s for s in seeds if a[s][metric] and not b[s][metric]],
                **paired_counts([a[s][metric] for s in seeds], [b[s][metric] for s in seeds])))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"counts.csv", rows)
    write_json(args.output/"comparisons.json", dict(comparisons=comparisons,
        inputs={str(path/name):digest(path/name) for path in paths
                for name in ("config.json", "summary.json", "push960_episodes.json")},
        source_sha256=digest(Path(__file__)),
        scope="Exploratory development analysis, one training seed; not confirmatory significance",
        freeze_sec=config[2]["freeze_residual_after_sec"],
        selected_condition=args.condition,
        input_condition_sets=[c["conditions"] for c in config]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for offset, metric, label, color in [(-.25, "success30", "30 s continuous", "#686868"),
            (0, "post_event_success", "2 s event window", "#b35b22"),
            (.25, "clean_sustained_post_event_success", "Clean window through end", "#167d8d")]:
        bars = ax.bar(np.arange(3)+offset, [r[metric] for r in rows], width=.24, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f", fontsize=9)
    ax.set(xticks=range(3), xticklabels=labels, ylim=(0, rows[0]["n"]*1.15),
           ylabel=f"Successful cases / {rows[0]['n']}", title="Paired development push test (not held-out)")
    if rows[0]["n"] <= 16:
        ax.set_yticks(range(rows[0]["n"]+1))
    ax.legend(fontsize=9)
    fig.savefig(args.output/"feedback_ablation.png", dpi=180)
    plt.close(fig)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
