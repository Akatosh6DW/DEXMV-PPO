"""Paired, two-way bootstrap for the registered contact-v2 validation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


CONDITIONS = ("nominal", "friction60", "push960", "mass200")
PRIMARY = "clean_sustained_post_event_success"


def paired_two_way(baseline, candidates, draws=10000, seed=140):
    """Resample runs and shared cases, never duplicate independent baselines."""
    base, runs = np.asarray(baseline), np.asarray(candidates)
    if base.ndim != 1 or runs.ndim != 2 or runs.shape[1] != len(base):
        raise ValueError("Expected baseline[cases] and candidates[runs, cases]")
    if not len(base) or not len(runs) or draws < 100:
        raise ValueError("Empty data or insufficient bootstrap draws")
    if not np.isin(base, [0, 1]).all() or not np.isin(runs, [0, 1]).all():
        raise ValueError("Outcomes must be binary and finite")
    base, runs = base.astype(float), runs.astype(float)
    delta = runs-base[None, :]
    rng = np.random.default_rng(seed)
    run_indices = rng.integers(len(runs), size=(draws, len(runs)))
    case_indices = rng.integers(len(base), size=(draws, len(base)))
    sampled = delta[run_indices[:, :, None], case_indices[:, None, :]].mean(axis=(1, 2))
    return dict(n_cases=len(base), n_runs=len(runs), baseline_count=int(base.sum()),
        candidate_counts=runs.sum(axis=1).astype(int).tolist(),
        baseline_rate=float(base.mean()), candidate_mean_rate=float(runs.mean()),
        mean_difference=float(delta.mean()), per_run_difference=delta.mean(axis=1).tolist(),
        gained_counts=(delta > 0).sum(axis=1).tolist(), lost_counts=(delta < 0).sum(axis=1).tolist(),
        paired_two_way_ci95=np.quantile(sampled, [.025, .975]).tolist(), draws=draws)


def load_evaluation(path, seeds):
    config = json.loads((path/"config.json").read_text())
    if json.loads((path/"summary.json").read_text())["status"] != "completed":
        raise ValueError(f"Incomplete evaluation: {path}")
    if (config["seeds"] != seeds or config["horizon"] != 800
            or sorted(config["conditions"]) != sorted(CONDITIONS)
            or config.get("backend") != "cpu"
            or not config.get("evaluation_only") or config.get("feedback_ablation")
            or config.get("phase_guard") is not None):
        raise ValueError(f"Not the registered full evaluation: {path}")
    episodes = {}
    for condition in CONDITIONS:
        rows = json.loads((path/f"{condition}_episodes.json").read_text())
        if len(rows) != len(seeds) or sorted(r["seed"] for r in rows) != seeds:
            raise ValueError(f"Missing or duplicate cases: {path}/{condition}")
        rows = sorted(rows, key=lambda r: r["seed"])
        for row in rows:
            for key in ("success30", "success15", "forbidden", "pre_event_valid",
                        "post_event_success", "maintained", "recovered", PRIMARY,
                        "clean_sustained_recovery"):
                if type(row[key]) is not bool:
                    raise ValueError(f"Expected boolean {key}: {path}")
            for key in ("penetration_m", "peak_force_n", "pad_hold_sec", "broad_hold_sec"):
                if not np.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f"Invalid {key}: {path}")
            if row["success30"] or (condition == "push960" and row[PRIMARY]):
                if row["forbidden"] or row["penetration_m"] > .003:
                    raise ValueError(f"Successful case violates contact limits: {path}")
        episodes[condition] = rows
    return config, episodes


def summarize(baseline, candidates):
    comparisons, counts = [], []
    for condition in CONDITIONS:
        metrics = ["success30"]
        if condition == "push960":
            metrics += ["success15", "pre_event_valid", "maintained", "recovered",
                        "post_event_success", PRIMARY, "clean_sustained_recovery"]
        for metric in metrics:
            comparisons.append(dict(condition=condition, metric=metric,
                **paired_two_way([e[metric] for e in baseline[condition]],
                    [[e[metric] for e in run[condition]] for run in candidates])))
        for label, data in [("parent", baseline)] + [(f"repeat_{i+1}", r) for i, r in enumerate(candidates)]:
            rows = data[condition]
            counts.append(dict(group=label, condition=condition, n=len(rows),
                **{metric:sum(e[metric] for e in rows) for metric in metrics},
                forbidden_count=sum(e["forbidden"] for e in rows),
                penetration_over_limit_count=sum(e["penetration_m"] > .003 for e in rows),
                max_penetration_mm=1000*max(e["penetration_m"] for e in rows),
                peak_force_n=max(e["peak_force_n"] for e in rows),
                mean_pad_hold_sec=float(np.mean([e["pad_hold_sec"] for e in rows])),
                mean_broad_hold_sec=float(np.mean([e["broad_hold_sec"] for e in rows])),
                sustained_recovery_with_broad_hold_over_37_sec=sum(
                    e["clean_sustained_recovery"] and e["broad_hold_sec"] > 37 for e in rows)))
    primary = next(r for r in comparisons if r["metric"] == PRIMARY)
    retention = [r for r in comparisons if r["condition"] != "push960"]
    gates = dict(at_least_three_repeats=len(candidates) >= 3,
        push_gain_at_least_15pp=primary["mean_difference"] >= .15-1e-12,
        no_repeat_push_regression=min(primary["per_run_difference"]) >= 0,
        retention_drop_at_most_5pp=all(r["mean_difference"] >= -.05-1e-12 for r in retention),
        paired_gain_ci_excludes_zero=primary["paired_two_way_ci95"][0] > 0)
    return dict(comparisons=comparisons, counts=counts, gates=gates,
        statistical_gates_passed=all(gates.values()),
        scope="Only registered simulation statistics; not live-feedback, hardware, or whole-goal completion")


def validate_runtime(reference, candidate):
    for key in ("source_sha256", "jax_version", "mujoco_version", "numpy_version",
                "jax_default_matmul_precision", "jax_enable_x64", "jax_pmap_shmap_merge"):
        if key not in reference or key not in candidate or candidate[key] != reference[key]:
            raise ValueError("Evaluation code/runtime mismatch or missing setting: " + key)


def include_legacy_comparison(result, legacy):
    """A favorable same-graph baseline cannot override legacy-route regression."""
    result["legacy_baseline_comparisons"] = legacy["comparisons"]
    result["legacy_baseline_gates"] = legacy["gates"]
    result["counts"].extend(dict(row, group="legacy_single_network_parent")
                            for row in legacy["counts"] if row["group"] == "parent")
    result["gates"]["legacy_execution_gates_passed"] = legacy["statistical_gates_passed"]
    result["statistical_gates_passed"] = all(result["gates"].values())
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_controller_roles(selection, configs):
    kind = selection.get("controller", "single")
    if kind not in ("single", "latched_motion_v1"):
        raise ValueError("Unregistered selected controller")
    candidates = selection["candidates"]
    if len(configs) != len(candidates)+2:
        raise ValueError("Need parent, all candidates and zero-reference evaluations")
    baseline = selection.get("baseline_evaluation", dict(method="residual", motion_residual=None,
        checkpoint_sha256=selection["parent_checkpoint_sha256"]))
    expected = [baseline] + [dict(method="motion_residual" if kind == "latched_motion_v1" else "residual",
        checkpoint_sha256=r["checkpoint_sha256"],
        motion_residual=r["composite_origin"]["metadata"] if kind == "latched_motion_v1" else None)
        for r in candidates] + [dict(method="zero_residual_reference", checkpoint_sha256=None, motion_residual=None)]
    if kind == "latched_motion_v1":
        origin = candidates[0]["composite_origin"]
        if (baseline["checkpoint_sha256"] != origin["zero_correction_checkpoint_sha256"]
                or baseline["motion_residual"] != origin["metadata"] or baseline["method"] != "motion_residual"):
            raise ValueError("Composite baseline must be the verified zero-new-branch controller")
    elif (baseline["method"] != "residual" or baseline.get("motion_residual") is not None
            or baseline["checkpoint_sha256"] != selection["parent_checkpoint_sha256"]):
        raise ValueError("Single-controller baseline must be the frozen parent")
    for config, role in zip(configs, expected):
        for key in ("method", "checkpoint_sha256", "motion_residual"):
            if config.get(key) != role[key]:
                raise ValueError("Wrong registered controller role: " + key)
        if role["motion_residual"] is not None:
            if role["motion_residual"]["base_checkpoint_sha256"] != selection["parent_checkpoint_sha256"]:
                raise ValueError("Composite evaluation uses a different frozen parent")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True,
                   help="Same-model zero-residual video reference ablation")
    p.add_argument("--legacy-baseline", type=Path,
                   help="Required for latched motion: original single-network parent execution")
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--selection", type=Path, required=True,
                   help="Pre-test frozen selection with model/reference hashes, checkpoints and training seeds")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    selection = json.loads(args.selection.read_text())
    needs_legacy = selection.get("controller", "single") == "latched_motion_v1"
    if needs_legacy != bool(args.legacy_baseline):
        raise ValueError("Latched-motion validation requires both same-graph and legacy parent baselines")
    if selection["status"] != "frozen_before_held_out":
        raise ValueError("Selection was not frozen before the held-out test")
    if digest(Path(selection["protocol"])) != selection["protocol_sha256"]:
        raise ValueError("Registered protocol changed after selection")
    seeds = selection["test_seeds"]
    if seeds != list(range(150000, 150064)) or len(args.candidates) < 3:
        raise ValueError("This registered protocol requires 64 held-out cases and >=3 repeats")
    selected = selection["candidates"]
    if len(selected) != len(args.candidates) or len({r["training_seed"] for r in selected}) != len(selected):
        raise ValueError("Need distinct registered training repeats")
    for candidate in selected:
        path = Path(candidate["run_config"])
        if digest(path) != candidate["run_config_sha256"]:
            raise ValueError("Training configuration changed after selection")
        config = json.loads(path.read_text())
        if config["seed"] != candidate["training_seed"]:
            raise ValueError("Claimed repeat seed differs from training record")
        if any(digest(Path(path)) != sha for path, sha in candidate["training_config_sha256"].items()):
            raise ValueError("An auxiliary training configuration changed after selection")
        if selection.get("controller") == "latched_motion_v1":
            origin = candidate["composite_origin"]
            for key in ("initializer", "zero_correction_checkpoint", "base_config"):
                if digest(Path(origin[key])) != origin[key+"_sha256"]:
                    raise ValueError("Composite origin changed after selection: " + key)
    if digest(Path(selection["parent_checkpoint"])) != selection["parent_checkpoint_sha256"]:
        raise ValueError("Frozen parent changed after selection")
    groups = [args.baseline] + args.candidates + [args.reference]
    loaded = [load_evaluation(path, seeds) for path in groups]
    validate_controller_roles(selection, [config for config, _ in loaded])
    for i, (config, _) in enumerate(loaded):
        for key in ("model_sha256", "reference_sha256", "model_assets_sha256"):
            if config[key] != selection[key]:
                raise ValueError("Selected model/reference mismatch")
        validate_runtime(loaded[0][0], config)
        if any(selection["evaluation_source_sha256"].get(name) != sha
               for name, sha in config["source_sha256"].items()):
            raise ValueError("Evaluation code changed after pre-test selection")
    candidates = [item[1] for item in loaded[1:-1]]
    result = summarize(loaded[0][1], candidates)
    if needs_legacy:
        legacy_config, legacy_episodes = load_evaluation(args.legacy_baseline, seeds)
        if (legacy_config["method"] != "residual" or legacy_config.get("motion_residual") is not None
                or legacy_config["checkpoint_sha256"] != selection["parent_checkpoint_sha256"]):
            raise ValueError("Legacy baseline must execute the original single-network frozen parent")
        for key in ("model_sha256", "reference_sha256", "model_assets_sha256"):
            if legacy_config[key] != selection[key]:
                raise ValueError("Legacy baseline model/reference mismatch")
        validate_runtime(loaded[0][0], legacy_config)
        if any(selection["evaluation_source_sha256"].get(name) != sha
               for name, sha in legacy_config["source_sha256"].items()):
            raise ValueError("Legacy baseline code changed after selection")
        legacy = summarize(legacy_episodes, candidates)
        include_legacy_comparison(result, legacy)
        groups.append(args.legacy_baseline)
    reference = summarize(loaded[-1][1], candidates)
    result["reference_comparisons"] = reference["comparisons"]
    result["counts"].extend(dict(row, group="zero_residual_reference")
                            for row in reference["counts"] if row["group"] == "parent")
    result["selection_sha256"] = digest(args.selection)
    result["source_sha256"] = digest(Path(__file__))
    result["input_sha256"] = {str(path/name):digest(path/name) for path in groups
        for name in ["config.json", "summary.json"] + [f"{c}_episodes.json" for c in CONDITIONS]}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"statistics.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.output/"counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in result["counts"] for k in r)))
        writer.writeheader()
        writer.writerows(result["counts"])
    print(json.dumps(result["gates"]))


if __name__ == "__main__":
    main()
