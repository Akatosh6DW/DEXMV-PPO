"""Plot completed contact diagnostics separately from PPO learning curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from s13_runtime import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
        default=Path("artifacts/orca_benchmark_suite/S14"))
    args = parser.parse_args()
    root, inputs = args.root, {}

    def completed(directory):
        path = root / directory / "summary.json"
        result = json.loads(path.read_text())
        if result["status"] != "completed":
            raise ValueError("Incomplete diagnostic: " + directory)
        inputs[str(path)] = digest(path)
        return result["rows"]

    slip = completed("D16_slip_model")
    timestep = completed("D19_noslip_timestep")
    reference = completed("D20_contact_v2_zero_reference")
    baseline = root / "contact_v2_runs/E13_push_training/robustness_metrics.csv"
    frozen = [r for r in csv.DictReader(baseline.open()) if int(r["step"]) == 0]
    conditions = ["nominal", "friction60", "push960", "mass200"]
    if sorted(r["condition"] for r in frozen) != sorted(conditions):
        raise ValueError("Need all four frozen initial conditions, not a partial baseline")
    inputs[str(baseline)] = digest(baseline)
    out = root / "contact_analysis"
    out.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    modes = ["original", "impratio10", "impratio40", "noslip1", "noslip3"]
    for i, mode in enumerate(modes):
        y = [-r["final_z_change_mm"] for r in slip if r["mode"] == mode]
        axes[0].scatter(np.full(len(y), i), y, color="#167d8d")
        axes[0].plot([i-.22, i+.22], [np.mean(y)]*2, color="#252525")
    axes[0].set(xticks=range(len(modes)), xticklabels=modes,
        ylabel="Downward drift after 20 s (mm)", title="D16: same state and fixed joint targets")
    axes[0].tick_params(axis="x", labelrotation=30)
    axes[0].set_ylim(bottom=0)

    dts = [.005, .0025, .001, .0005]
    for condition, label, color in [("nominal", "Nominal", "#167d8d"),
                                    ("friction60", "Friction x0.6", "#b35b22")]:
        groups = [[r for r in timestep if r["dt"] == dt and r["condition"] == condition]
                  for dt in dts]
        rates = [np.mean([r["clean"] and r["final_hold_sec"] >= 5 for r in group]) for group in groups]
        axes[1].plot(range(4), np.array(rates)*100, "o-", label=label, color=color)
    axes[1].set(xticks=range(4), xticklabels=["5", "2.5", "1", "0.5"],
        xlabel="Integration timestep (ms)", ylabel="Clean final hold >=5 s (%)",
        title="D19: NoSlip3, 8 s diagnostic, n=4", ylim=(-5, 110))
    axes[1].legend()

    for offset, data, label, color in [(-.18, reference, "Reference only", "#167d8d"),
                                     (.18, frozen, "Frozen E07 (no new PPO)", "#b35b22")]:
        values = [100*float(next(r for r in data if r["condition"] == c)["success30"])
                  for c in conditions]
        axes[2].bar(np.arange(4)+offset, values, width=.35, color=color, label=label)
    axes[2].set(xticks=range(4), xticklabels=["Nominal", "Friction .6", "Push 9.6N", "Mass x2"],
        ylabel="Strict 30 s success (%)", ylim=(0, 120),
        title="D20 vs E13 step0: contact-v2, n=16")
    axes[2].tick_params(axis="x", labelrotation=20)
    axes[2].legend(fontsize=8)
    fig.suptitle("Contact-model diagnostics, NOT PPO training gains", fontsize=14)
    fig.savefig(out / "contact_diagnostics.png", dpi=180)
    plt.close(fig)
    write_json(out / "provenance.json", dict(inputs=inputs, source_sha256=digest(Path(__file__)),
        frozen_rows=frozen, note="Exploratory development diagnostics; no final held-out results",
        caution="Different panels use different protocols; D19 is not 30-second success"))
    print(out / "contact_diagnostics.png")


if __name__ == "__main__":
    main()
