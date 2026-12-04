"""Paired development statistics; resampling cases is not training replication."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from analyze_s14 import paired_counts


def paired_outcomes(old, new, metric):
    a, b = {r["seed"]:r for r in old}, {r["seed"]:r for r in new}
    if len(a) != len(old) or len(b) != len(new) or not a or a.keys() != b.keys():
        raise ValueError("Require unique matching episode identities")
    seeds = sorted(a)
    if not all(161000 <= s < 161032 for s in seeds):
        raise ValueError("Development cases only")
    if any(type(r[metric]) is not bool for r in old+new):
        raise ValueError("Require Boolean measured outcomes")
    av, bv = [a[s][metric] for s in seeds], [b[s][metric] for s in seeds]
    result = paired_counts(av, bv)
    result.update(gained=[s for s,x,y in zip(seeds,av,bv) if y and not x],
                  lost=[s for s,x,y in zip(seeds,av,bv) if x and not y])
    return seeds, av, bv, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary = json.loads((args.evaluation/"summary.json").read_text())
    config = json.loads((args.evaluation/"config.json").read_text())
    if summary["status"] != "completed":
        p.error("Evaluation is not complete")
    steps = sorted(set(row["step"] for row in summary["rows"]))
    if len(steps) != 2 or steps[0] != 0:
        p.error("Require measured initial and final checkpoints")
    records, matrix, labels, sources = [], [], [], []
    for condition, metric, label in (("nominal", "success30", "Nominal 30s"),
            ("push960", "success30", "Push: uninterrupted 30s"),
            ("push960", "clean_sustained_post_event_success", "Push: sustained/recovered")):
        paths = [args.evaluation/f"step_{step:09d}"/condition/"episodes.json" for step in steps]
        old, new = [json.loads(path.read_text()) for path in paths]
        seeds, av, bv, stats = paired_outcomes(old, new, metric)
        if seeds != config["seeds"]:
            raise ValueError("Configuration/episode identity mismatch")
        for step, values in zip(steps, (av,bv)):
            row = next(r for r in summary["rows"] if r["condition"] == condition and r["step"] == step)
            if abs(row[metric]-np.mean(values)) > 1e-12:
                raise ValueError("Summary disagrees with episode records")
        records.append(dict(condition=condition, metric=metric, **stats))
        matrix.extend([av, bv])
        labels.extend([label+" | start", label+" | end"])
        sources.extend(paths)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(scope="Exploratory development only; one training seed, reused cases; not confirmatory",
        baseline_step=steps[0], final_step=steps[-1], backend=config["backend"], comparisons=records,
        interval_scope="Case-only percentile bootstrap; no training-seed variability; exact paired test is separate",
        p_value_scope="Unadjusted descriptive tests; multiple endpoints and development selection remain",
        sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                 set(sources+[args.evaluation/"config.json", args.evaluation/"summary.json", Path(__file__)])})
    (args.output/"paired_statistics.json").write_text(json.dumps(report, indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.imshow(np.asarray(matrix, int), aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#e8a66a", "#338499"]), vmin=0, vmax=1)
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            ax.text(j, i, str(int(v)), ha="center", va="center", color="white" if v else "black")
    ax.set(xticks=range(len(seeds)), xticklabels=[str(s) for s in seeds],
           yticks=range(len(labels)), yticklabels=labels,
           title="Paired development outcomes: 1 = success, 0 = failure (one training seed)")
    ax.tick_params(axis="x", labelrotation=60)
    fig.savefig(args.output/"paired_outcomes.png", dpi=160)
    plt.close(fig)
    print(json.dumps(records), flush=True)


if __name__ == "__main__":
    main()
