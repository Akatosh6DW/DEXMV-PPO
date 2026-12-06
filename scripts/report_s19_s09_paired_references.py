"""Summarize the three complete S09 seed-paired reference curves from the native audit."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


STEPS = (0, 40960, 81920, 122880, 163840)
SEEDS = (9101, 9102, 9103)
CASES = {"uniform": 128, "web": 32, "x": 32, "y": 32, "z": 32}


def load_arm(heldout, name, group, native, common_reset):
    points = native["curves"][name]["points"]
    if sorted(map(int, points)) != list(STEPS):
        raise ValueError(f"Incomplete {name}/{group} checkpoint series")

    labels, panel_hashes, weight_hashes = [], [], []
    for step in STEPS:
        path = heldout / name / group / f"step_{step:09d}.json"
        raw = path.read_bytes()
        recorded = points[str(step)]
        checksum = sha256(raw).hexdigest()
        if checksum != recorded["evaluation_sha256"]:
            raise ValueError(f"Panel changed after the native audit: {path}")

        panel = json.loads(raw)
        cases = panel["episodes"]
        case_seeds = [case["seed"] for case in cases]
        reset = (case_seeds, panel["initial_qpos_sha256"])
        if common_reset is None:
            common_reset = reset
        if reset != common_reset or len(cases) != len(set(case_seeds)) or len(cases) != CASES[group]:
            raise ValueError(f"Unmatched held-out cases: {path}")
        if len(reset[1]) != len(cases):
            raise ValueError(f"Missing initial state hashes: {path}")

        successes = [case["success30"] for case in cases]
        if sum(successes) != recorded["success30"] or sum(successes) != panel["success30"]:
            raise ValueError(f"Episode outcomes disagree with the native report: {path}")
        labels.append(successes)
        panel_hashes.append(checksum)
        weight_hashes.append(recorded["checkpoint_sha256"])
    return labels, panel_hashes, weight_hashes, common_reset


def compare_seed(heldout, seed, group, native, common_reset):
    original = f"original_s{seed}"
    recovery = f"recovery_s{seed}" if seed == 9101 else f"recovery_R1_s{seed}"
    old, old_panels, old_weights, common_reset = load_arm(heldout, original, group, native, common_reset)
    new, new_panels, new_weights, common_reset = load_arm(heldout, recovery, group, native, common_reset)
    old_counts = list(map(sum, old))
    new_counts = list(map(sum, new))
    delta = [(b - a) / CASES[group] for a, b in zip(old_counts, new_counts, strict=True)]
    area = sum(
        (delta[i] + delta[i + 1]) / 2 * (end - start) / STEPS[-1]
        for i, (start, end) in enumerate(zip(STEPS[:-1], STEPS[1:], strict=True))
    )
    native_contrast = native["learning_curve_contrasts"][original]
    for name, value in (("auc", area), ("auc_above_initial", area - delta[0])):
        if not isclose(value, native_contrast[name]["net_difference"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{name} differs from the native report for {seed}/{group}")

    gains = sum(after and not before for before, after in zip(old[-1], new[-1], strict=True))
    losses = sum(before and not after for before, after in zip(old[-1], new[-1], strict=True))
    paired = native["mapped_vs_controls"][original][str(STEPS[-1])]
    if (gains, losses) != (paired["gained"], paired["lost"]):
        raise ValueError(f"Terminal case pairing differs for {seed}/{group}")
    result = dict(
        original_counts=old_counts, R1_counts=new_counts, final_gained=gains, final_lost=losses,
        R1_minus_original_auc=area, R1_minus_original_auc_above_initial=area - delta[0],
        original_confirmation=native["curves"][original]["curve"]["confirmation_step"],
        R1_confirmation=native["curves"][recovery]["curve"]["confirmation_step"],
        checkpoint_sha256={original: old_weights, recovery: new_weights},
        panel_sha256={original: old_panels, recovery: new_panels},
    )
    return result, common_reset


def summarize(heldout, report):
    groups = {}
    for group, count in CASES.items():
        common_reset = None
        by_seed = {}
        for seed in SEEDS:
            native = report["seeds"][str(seed)]["heldout"]["strata"][group]
            by_seed[str(seed)], common_reset = compare_seed(heldout, seed, group, native, common_reset)

        def mean_rates(key):
            return [mean(row[key][i] / count for row in by_seed.values()) for i in range(len(STEPS))]

        groups[group] = dict(
            cases_per_seed=count, per_seed=by_seed, original_mean=mean_rates("original_counts"),
            R1_mean=mean_rates("R1_counts"),
            mean_auc_difference=mean(row["R1_minus_original_auc"] for row in by_seed.values()),
            mean_auc_difference_above_initial=mean(row["R1_minus_original_auc_above_initial"] for row in by_seed.values()),
        )
    return dict(
        training_seeds=SEEDS, steps=STEPS, formal_panels_verified=report["verified_heldout"],
        paired_method_panels=2 * len(SEEDS) * len(STEPS) * len(CASES), threshold=.75, groups=groups,
        scope="Descriptive training-seed means. The same held-out resets are reused across seeds and checkpoints.",
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True, help="S09 JSON output of the native report_progress")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    heldout = repo / "artifacts/orca_benchmark_suite/S19/S09/formal/heldout"
    result = summarize(heldout, json.loads(args.progress.read_bytes()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
