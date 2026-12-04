"""Pair completed CPU development repeats with both execution baselines.

This entry cannot read the held-out seed bank or promote a final method.
GPU callbacks are retained as a separate diagnostic, never pooled with CPU.
"""

import argparse
import csv
import json
from pathlib import Path

from analyze_s14_repeats import read_runs
from summarize_s14_validation import (
    CONDITIONS, PRIMARY, digest, load_evaluation, summarize, validate_runtime,
)


def validate_configs(configs, legacy, zero_sha, final_shas):
    if len(final_shas) < 3 or len(configs) != len(final_shas)+1:
        raise ValueError("Need all completed repeats and the same-graph baseline")
    base = configs[0]
    if base.get("backend") != "cpu" or base.get("seeds") != list(range(140000, 140016)):
        raise ValueError("Only the fixed 16-case CPU development bank is allowed")
    motion = base.get("motion_residual")
    if not motion or motion.get("gate_memory") != "episode_running_max":
        raise ValueError("Expected registered latched controller")
    for config, sha in zip(configs, [zero_sha, *final_shas]):
        if (config.get("method") != "motion_residual" or config.get("motion_residual") != motion
                or config.get("checkpoint_sha256") != sha):
            raise ValueError("Wrong composite role, source weights or controller")
    if (legacy.get("method") != "residual" or legacy.get("motion_residual") is not None
            or legacy.get("checkpoint_sha256") != motion["base_checkpoint_sha256"]):
        raise ValueError("Legacy baseline must use the original frozen network")
    for config in [*configs, legacy]:
        validate_runtime(base, config)
        for key in ("backend", "seeds", "conditions", "horizon", "model_sha256",
                    "reference_sha256", "model_assets_sha256"):
            if key not in config or config[key] != base[key]:
                raise ValueError("Unpaired CPU development evaluation: " + key)
        if config.get("feedback_ablation") or config.get("phase_guard") is not None:
            raise ValueError("Full feedback is required")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--evaluations", nargs="+", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--legacy-baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    runs, hashes = read_runs(args.runs, "latched_motion_v1")
    if len(args.evaluations) != len(runs):
        raise ValueError("Evaluate every repeat, in matching order")
    seeds = list(range(140000, 140016))
    paths = [args.baseline, *args.evaluations, args.legacy_baseline]
    loaded = [load_evaluation(path, seeds) for path in paths]
    final_step = max(runs[0]["steps"])
    final_shas = [digest(path/f"step_{final_step:09d}/params.pkl") for path in args.runs]
    zero_sha = digest(args.runs[0]/"step_000000000/params.pkl")
    validate_configs([c for c,_ in loaded[:-1]], loaded[-1][0], zero_sha, final_shas)
    for path, (config, _) in zip(paths, loaded):
        if digest(Path(config["checkpoint"])) != config["checkpoint_sha256"]:
            raise ValueError("Evaluated checkpoint changed: " + str(path))
        for name in ["config.json", "summary.json"]+[f"{c}_episodes.json" for c in CONDITIONS]:
            hashes[str(path/name)] = digest(path/name)
    candidates = [episodes for _,episodes in loaded[1:-1]]
    result = summarize(loaded[0][1], candidates)
    legacy = summarize(loaded[-1][1], candidates)
    result.update(legacy_comparisons=legacy["comparisons"],
        legacy_development_gates=legacy["gates"],
        scope="Exploratory reused development cases; not held-out or final validation",
        final_candidate_promoted=False, held_out_opened=False, backend="cpu",
        common_final_step=final_step, training_seeds=[r["training_seed"] for r in runs],
        input_sha256=hashes, source_sha256=digest(Path(__file__)))
    result["development_gates"] = result.pop("gates")
    result["development_statistical_gates_passed"] = result.pop("statistical_gates_passed")
    result["counts"].extend(dict(r, group="legacy_parent") for r in legacy["counts"] if r["group"] == "parent")
    # Keep callback results separate; equal seeds do not imply equal numerics.
    gpu_rows = []
    for i, run in enumerate(runs):
        for condition in CONDITIONS:
            episodes = run["steps"][final_step][condition]
            if sorted(episodes) != seeds:
                raise ValueError("GPU development cases do not match")
            gpu_rows.append(dict(training_seed=run["training_seed"], condition=condition,
                success30=sum(e["success30"] for e in episodes.values()),
                sustained_push=sum(e[PRIMARY] for e in episodes.values())))
    result["separate_gpu_callback_counts"] = gpu_rows
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"statistics.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.output/"counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in result["counts"] for k in r)))
        writer.writeheader()
        writer.writerows(result["counts"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, condition in zip(axes.flat, CONDITIONS):
        metric = PRIMARY if condition == "push960" else "success30"
        counts = {r["group"]:r for r in result["counts"] if r["condition"] == condition}
        labels = [str(r["training_seed"]) for r in runs]
        x = np.arange(len(runs))
        cpu = [counts[f"repeat_{i+1}"][metric] for i in range(len(runs))]
        gpu = [r["sustained_push" if condition == "push960" else "success30"]
               for r in gpu_rows if r["condition"] == condition]
        for offset, values, name, color in ((-.18,cpu,"CPU final","#177e89"),(.18,gpu,"GPU callback","#ba6a35")):
            bars = ax.bar(x+offset, values, width=.34, label=name, color=color)
            ax.bar_label(bars, fontsize=9)
        ax.axhline(counts["parent"][metric], color="#555555", linestyle="--", label="CPU zero-new-branch")
        ax.axhline(counts["legacy_parent"][metric], color="#833d52", linestyle=":", label="CPU legacy parent")
        ax.set(xticks=x, xticklabels=labels, ylim=(0,18), yticks=[0,4,8,12,16],
            title=f"{condition}: {'sustained post-push' if condition == 'push960' else 'success30'}",
            xlabel="Fine-tuning seed", ylabel="Successes / 16 development cases")
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.savefig(args.output/"cpu_gpu_development.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result["development_gates"]))


if __name__ == "__main__":
    main()
