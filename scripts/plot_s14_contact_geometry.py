"""Plot the selected D30 failure's contact margins, not aggregate performance."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--labels", nargs=2, default=["Frozen parent", "E13 trained"])
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    runs = report["results"]
    if len(runs) != 2 or runs[0]["seed"] != runs[1]["seed"]:
        raise ValueError("Need the paired parent/trained diagnostic")
    labels, colors = args.labels, ["#167d8d", "#b35b22"]
    fingers = ("thumb", "index", "middle")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for i, (run, label, color) in enumerate(zip(runs, labels, colors)):
        snapshots = run["snapshots"]
        final = snapshots[-1]["contacts"]
        values = [min(c["side_margin"] for c in final if c["finger"] == f) for f in fingers]
        bars = axes[0].bar(np.arange(3)+(i-.5)*.34, values, width=.33, color=color, label=label)
        axes[0].bar_label(bars, labels=[f"{v:+.3f}" for v in values], fontsize=9, padding=3)
        axes[1].plot([s["time_sec"] for s in snapshots],
            [min(c["side_margin"] for c in s["contacts"] if c["finger"] == "thumb") for s in snapshots],
            color=color, label=label, marker="o", markersize=4)
    for ax in axes:
        ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
        ax.set_ylabel("Lateral margin: 0.5 - |local normal Y|")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=.18)
    axes[0].set(xticks=range(3), xticklabels=fingers, ylim=(-.08, .38), title="Final contact geometry (40 s)")
    axes[1].set(xlabel="Simulation time (s)", title="Thumb crosses the fixed pad boundary", ylim=(-.05, .025))
    fig.suptitle(f"Selected development case {runs[0]['seed']}: neither controller drops the object")
    fig.savefig(args.report.parent/"contact_margins.png", dpi=180)
    plt.close(fig)
    print(args.report.parent/"contact_margins.png")


if __name__ == "__main__":
    main()
