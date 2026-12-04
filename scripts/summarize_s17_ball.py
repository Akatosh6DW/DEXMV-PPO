"""Aggregate S17 per-training-seed learning curves and held-out ball results."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np

from probe_s17_ball import save_json
from s17_ball import CENTER, MAX_FORCE, MAX_PENETRATION, MAX_STRAIN, OUT

MATERIALS = ("rigid", "soft")
METHODS = ("pure", "bc", "residual", "curriculum")
COLORS = dict(pure="#5d687b", bc="#aa5126", residual="#196a71", curriculum="#715295")
LABELS = dict(pure="PPO", bc="BC + PPO", residual="Reference + residual PPO", curriculum="PPO curriculum")


def summarize_episodes(result):
    episodes = json.loads((result/"step_000000000/episodes.json").read_text())
    return dict(run=result.name, n=len(episodes), success=sum(e["success"] for e in episodes),
        lifted=sum(e["lifted"] for e in episodes),
        dropped=sum(e["final_center_m"][2]<CENTER[2]-.10 for e in episodes),
        early_terminated=sum(not e["survived"] for e in episodes),
        mesh_inversions=sum(e["min_volume_ratio"]<=0 for e in episodes),
        numerical_failures=sum(not e["numerical_ok"] for e in episodes),
        full_attempt_force_within_limit=sum(e["peak_force_n"]<=MAX_FORCE for e in episodes),
        full_attempt_strain_within_limit=sum(e["peak_strain"]<=MAX_STRAIN for e in episodes),
        strict_and_full_attempt_limits=sum(e["success"] and e["peak_force_n"]<=MAX_FORCE
                                           and e["peak_penetration_m"]<=MAX_PENETRATION
                                           and e["peak_strain"]<=MAX_STRAIN for e in episodes),
        force_max_n=max(e["peak_force_n"] for e in episodes),
        strain_max=max(e["peak_strain"] for e in episodes),
        strain_median=float(np.median([e["peak_strain"] for e in episodes])),
        penetration_max_m=max(e["peak_penetration_m"] for e in episodes),
        hold_mean_sec=float(np.mean([e["terminal_hold_sec"] for e in episodes])))


def read_results(root):
    test, training, groups = {}, {}, defaultdict(list)
    for material in MATERIALS:
        test[material], training[material] = {}, {}
        for folder in sorted((root/material).glob("*")):
            summary = folder/"summary.json"
            if not summary.is_file():
                continue
            if folder.name.startswith(("heldout_", "reference_")):
                test[material][folder.name] = summarize_episodes(folder)
                continue
            result = json.loads(summary.read_text())
            training[material][folder.name] = result["metrics"]
            match = re.fullmatch(r"(pure|bc|residual|curriculum)_s([0-9]+)_(base|push|near|full)", folder.name)
            if match:
                method, _, phase = match.groups()
                with (folder/"metrics.csv").open() as stream:
                    data = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
                groups[material,method,phase].append(data)
    return dict(heldout=test, training=training), groups


def plot_curves(groups, path):
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharex=True, sharey=True)
    for i, material in enumerate(MATERIALS):
        for j, phase in enumerate(("base", "push")):
            ax = axes[i,j]
            for method in METHODS[:-1]:
                curves = groups.get((material, method, phase))
                if not curves:
                    continue
                steps = np.asarray([r["step"] for r in curves[0]])/1000
                score = np.array([[r["success"] for r in curve] for curve in curves])*100
                ax.plot(steps, score.mean(0), "o-", color=COLORS[method],
                        label=f"{LABELS[method]} (n={len(curves)})", markersize=4)
                if len(curves) > 1:
                    ax.fill_between(steps, score.min(0), score.max(0), color=COLORS[method], alpha=.12)
            ax.set(title=f"{material.capitalize()}  ·  {'nominal PPO' if j==0 else 'disturbance PPO'}",
                   ylabel="Validation success (%)" if j==0 else "",
                   xlabel="PPO steps in phase (thousands)" if i==1 else "", ylim=(-4,104))
            ax.grid(alpha=.22)
            if ax.lines:
                ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    results, curves = read_results(args.root)
    save_json(args.root/"results.json", results)
    plot_curves(curves, args.root/"learning_curves.png")


if __name__ == "__main__":
    main()
