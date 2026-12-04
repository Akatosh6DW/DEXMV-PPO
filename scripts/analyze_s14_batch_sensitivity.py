"""Audit the selected D30/D32-D34 case; never reinterpret it as a benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with np.load(path) as archive:
        return {k: archive[k] for k in archive.files}


def equal_trace(left, right):
    return left.keys() == right.keys() and all(np.array_equal(left[k], right[k]) for k in left)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    directories = [args.root/name for name in (
        "D30_contact_failure_trained", "D32_thumb_cmc_bias",
        "D33_unwrapped_batch4", "D34_unwrapped_single_repeat")]
    configs = [json.loads((path/"config.json").read_text()) for path in directories]
    for field in ("model_sha256", "reference_sha256", "checkpoint_sha256", "backend"):
        if len({c[field] for c in configs}) != 1:
            raise ValueError("Not the matched diagnostic: " + field)
    traces = [path/name for path, name in zip(directories, (
        "friction60_preview.npz", "offset_+0.0000_friction60_preview.npz",
        "friction60_preview.npz", "friction60_preview.npz"))]
    a, zero, batch, repeat = [load(path) for path in traces]
    seed = 140015
    i, j = configs[0]["seeds"].index(seed), configs[2]["seeds"].index(seed)
    same_single, same_batch = equal_trace(a, repeat), equal_trace(zero, batch)
    if not same_single or not same_batch:
        raise ValueError("The claimed bitwise repetitions do not hold")
    if configs[0]["seeds"] != [seed] or configs[2]["seeds"] != list(range(140012, 140016)):
        raise ValueError("Unexpected evaluation batches")
    rows = {}
    for key in ("obs", "action", "requested_residual", "ctrl"):
        delta = np.max(np.abs(a[key][i].astype(float)-batch[key][j].astype(float)), axis=-1)
        rows[key] = dict(first_max_abs_difference=float(delta[0]),
                         trajectory_max_abs_difference=float(delta.max()))
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(seed=seed, condition="friction60", batch_sizes=[1, 4],
        singleton_repeat_bitwise_equal=same_single, batch_zero_wrapper_bitwise_equal=same_batch,
        initial_observation_equal=bool(np.array_equal(a["obs"][i, 0], batch["obs"][j, 0])),
        differences=rows,
        final_hold_sec=[float(a["hold"][i, -1]), float(batch["hold"][j, -1])],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in traces},
        scope="One selected development case; batching sensitivity, not a learning improvement",
        limitation="No claim about the exact XLA kernel or all cases; retain both outcomes")
    (args.output/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    t = .05*(np.arange(a["hold"].shape[1])+1)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)
    residual = np.max(np.abs(a["requested_residual"][i]-batch["requested_residual"][j]), axis=-1)
    axes[0].semilogy(t, np.maximum(residual, 1e-12), color="#a34a31")
    axes[0].set(ylabel="Max residual difference (rad)", title="Same weights and seed 140015: CPU batch 1 vs 4")
    for values, index, label, color in ((a, i, "Batch 1", "#a34a31"), (batch, j, "Batch 4", "#287c69")):
        axes[1].plot(t, values["hold"][index], label=label, color=color)
    axes[1].set(xlabel="Simulation time (s)", ylabel="Strict consecutive hold (s)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(args.output/"batch_sensitivity.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
