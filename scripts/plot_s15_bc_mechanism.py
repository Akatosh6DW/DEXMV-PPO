"""Plot the observed sampling intervention, regression error and BC-only rollout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sources = {}
    def read(path):
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    old = args.root/"P01_base_guided_s16001"
    new = args.root/"B01_base_guided_transition_s16001"
    cfgs = [read(run/"run_config.json") for run in (old,new)]
    for field in ("model_sha256", "reference_sha256", "dataset_sha256", "bc_updates", "seed"):
        if cfgs[0][field] != cfgs[1][field]:
            raise ValueError("BC intervention changes more than sampling: "+field)
    sampling = read(new/"bc_sampling_config.json")
    errors = read(args.root/"D10_bc_transition_error/diagnostic.json")
    if errors["dataset_sha256"] != sampling["dataset_sha256"] or sampling["dataset_sha256"] != cfgs[0]["dataset_sha256"]:
        raise ValueError("Different offline data")
    early, transition, holding, _ = sampling["phase_unique_counts"]
    if min(early, transition, holding) <= 0:
        raise ValueError("Missing training phase")
    probabilities = [[.5, .5*transition/(transition+holding), .5*holding/(transition+holding)],
                     sampling["batch_phase_probabilities"]]
    phases = ["acquisition", "before_release", "holding"]
    rms, successes, seeds = [], [], []
    for run in (old,new):
        checkpoint = run/"bc_params.pkl"
        checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        sources[str(checkpoint)] = checksum
        rows = [r for r in errors["rows"] if r["sha256"] == checksum and r["partition"] == "validation"]
        if sorted(r["phase"] for r in rows) != sorted(phases):
            raise ValueError("Missing or duplicate validation phases")
        rms.append([next(r["rms_target_error_rad"] for r in rows if r["phase"] == phase) for phase in phases])
        episodes = read(run/"step_000000000/episodes.json")
        seeds.append([e["seed"] for e in episodes])
        successes.append(sum(bool(e["success30"]) for e in episodes))
    if seeds[0] != seeds[1] or len(set(seeds[0])) != len(seeds[0]) or any(not 161000 <= s < 161032 for s in seeds[0]):
        raise ValueError("Require matching development episodes")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(sampling_probabilities=probabilities, validation_rms_target_rad=rms,
        bc_only_success_counts=successes, development_seeds=seeds[0], source_sha256=sources,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="One BC seed, four development rollout cases. Offline validation frames are not independent rollouts.",
        caveat="No PPO update in the third panel; does not establish recovery or novel algorithm superiority.")
    (args.output/"mechanism_data.json").write_text(json.dumps(report, indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(13,4.4), constrained_layout=True)
    names = ["0-1.5 s", "1.5-3 s", "3-40 s"]
    colors = ["#ad6240", "#257589"]
    for index, label in enumerate(("Original BC", "Phase-balanced BC")):
        x = np.arange(3)+(index-.5)*.36
        bars = axes[0].bar(x, np.array(probabilities[index])*100, .36, color=colors[index], label=label)
        axes[0].bar_label(bars, fmt="%.1f%%", fontsize=8, padding=3)
        bars = axes[1].bar(x, np.array(rms[index])*1000, .36, color=colors[index], label=label)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    axes[0].set(title="BC sampling probability", xticks=range(3), xticklabels=names,
                ylabel="Probability (%)", ylim=(0,65))
    axes[0].legend(fontsize=8)
    axes[1].set(title="Validation action-target RMS error", xticks=range(3), xticklabels=names,
                ylabel="Requested target error (mrad)", ylim=(0,9))
    bars = axes[2].bar([0,1], successes, color=colors, width=.55)
    axes[2].bar_label(bars, labels=[f"{s}/{len(seeds[0])}" for s in successes], padding=3)
    axes[2].set(title="BC-only initial rollout (no PPO yet)", xticks=[0,1],
                xticklabels=["Original BC", "Phase-balanced BC"], ylabel="Strict 30s successes",
                ylim=(0,len(seeds[0])+1), yticks=range(len(seeds[0])+1))
    fig.suptitle("Same demonstrations, model and 4000 BC updates; one development seed")
    fig.savefig(args.output/"bc_mechanism.png", dpi=160)
    plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k != "source_sha256"}), flush=True)


if __name__ == "__main__":
    main()
