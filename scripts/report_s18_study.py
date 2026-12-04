"""Verify S18 artifact coverage and generate paired held-out results."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from probe_s17_ball import save_json
from s18_physics import CONTEXTS, STUDY, TEST
from s18_study import EVAL_CAPS, FITS, FIT_SEEDS, METHODS, SPLITS, check_freeze, csv_write, digest, index, read_profiles
from s17_ball import MAX_STRAIN


BASELINES = (*METHODS, "original_zero", "selected_zero")


def validate_physical(row, name):
    if not 0. <= row["max_residual_rad"] <= row["cap"] + 1e-10:
        raise ValueError(f"Residual clamp exceeded in {name}")
    if row["pushed"] and len(row["events"]) != CONTEXTS[name].count:
        raise ValueError(f"Unexpected disturbance schedule in {name}")
    if row["sustained"] and (not row["full_quality"] or not all(
            e["ready"] and e["applied"] and e["recovery_sec"] <= .6 + 1e-10 for e in row["events"])):
        raise ValueError(f"Unverified recovery in {name}")
    if (row["sustained"] or row["delivery"]) and (row["through_tick"] != 181 or not row["numerical_ok"]
           or max(row["phase_strain"]) > MAX_STRAIN or row["forbidden_n"] >= .02 or row["depth_m"] > .003):
        raise ValueError(f"Invalid contact or numerical output in {name}")


def read_test(directory, lock, lock_sha):
    seeds = SPLITS["test"][1]
    data = {}
    actual = {}
    selections = []
    for fit_seed in FIT_SEEDS:
        folder = directory/f"test_{fit_seed}"
        protocol = json.loads((folder/"protocol.json").read_bytes())
        frozen = lock["selections"][str(fit_seed)]
        if protocol["mode"] != "test" or protocol["upstream"] != dict(lock_sha256=lock_sha, ranked=frozen, seed=fit_seed):
            raise ValueError("Test artifact used unexpected selection")
        if digest(protocol["policy"]) != protocol["policy_sha256"]:
            raise ValueError("Changed held-out PPO")
        profiles = read_profiles(folder)
        rows = index(profiles)
        expected = {(name, seed, candidate, push, cap) for name, candidate, seed, limits in protocol["cases"]
                    for push, cap in ((False, 0.), *((True, x) for x in limits))}
        if rows.keys() != expected:
            raise ValueError("Physical rollout coverage differs from locked protocol")
        for (name, _, _, _, _), episode in rows.items():
            validate_physical(episode, name)
        actual[fit_seed] = len(rows)
        for row in frozen:
            name, cap = row["context"], row["cap"]
            for method in BASELINES:
                candidate = row[method] if method in METHODS else row["phase"] if method == "selected_zero" else 0
                bound = 0. if method.endswith("_zero") else cap
                selections.append(dict(fit_seed=fit_seed, context=name, cap=cap, method=method,
                                       candidate=candidate))
                for seed in seeds:
                    data[fit_seed, name, cap, method, seed] = (rows[name, seed, candidate, True, bound],
                                                                rows[name, seed, candidate, False, 0.])
    return data, actual, selections


def summarize(data):
    groups = defaultdict(list)
    for (fit_seed, name, cap, method, _), episode in data.items():
        for kind in ("all", name):
            groups[kind, cap, method].append(episode)
    out = []
    for (kind, cap, method), values in groups.items():
        out.append(dict(context=kind, cap=cap, method=method, cases=len(values),
                        success=sum(a["sustained"] for a, _ in values), nominal=sum(b["delivery"] for _, b in values),
                        clipped=sum(a["clipped_ticks"] > 0 for a, _ in values),
                        numerical=sum(not a["numerical_ok"] for a, _ in values),
                        strain_rejects=sum(max(a["phase_strain"]) > MAX_STRAIN for a, _ in values),
                        forbidden=sum(a["forbidden_n"] >= .02 for a, _ in values),
                        max_residual_rad=max(a["max_residual_rad"] for a, _ in values),
                        median_peak_residual_rad=float(np.median([a["max_residual_rad"] for a, _ in values])),
                        median_residual_rms_rad=float(np.median([a["residual_rms_rad"] for a, _ in values]))))
    return out


def paired(data, cap, baseline, proposed="phase"):
    seeds = SPLITS["test"][1]
    left = np.array([data[fit, name, cap, proposed, seed][0]["sustained"]
                     for fit, name, seed in product(FIT_SEEDS, TEST, seeds)], int)
    right = np.array([data[fit, name, cap, baseline, seed][0]["sustained"]
                      for fit, name, seed in product(FIT_SEEDS, TEST, seeds)], int)
    diff = (left-right).reshape(len(FIT_SEEDS), len(TEST), len(seeds))
    rng = np.random.default_rng(839)
    sampled = [diff[np.ix_(rng.integers(len(FIT_SEEDS), size=len(FIT_SEEDS)), np.arange(len(TEST)),
                           rng.integers(len(seeds), size=len(seeds)))].mean() for _ in range(2500)]
    return dict(cap=cap, baseline=baseline, proposed=proposed, cases=len(left),
                baseline_pass=int(right.sum()), proposed_pass=int(left.sum()),
                gains=int(np.sum(diff > 0)), losses=int(np.sum(diff < 0)), difference=float(diff.mean()),
                crossed_bootstrap_95ci=np.quantile(sampled, [.025, .975]).tolist(),
                per_replicate=diff.sum(axis=(1, 2)).tolist())


def transfer(folder):
    protocol = json.loads((folder/"protocol.json").read_bytes())
    info = json.loads((folder/"complete.json").read_bytes())
    rows = {}
    for c, cap, force in protocol["case_specs"]:
        bundle = json.loads((folder/f"case_{c}_{cap:.2f}_{force:g}.json").read_bytes())
        if bundle["summary"]["max_requested_rad"] > cap + 1e-7 or [e["seed"] for e in bundle["episodes"]] != protocol["seeds"]:
            raise ValueError("DexMV physical clamp or test coverage differs")
        if any(e["clean_sustained_post_event_success"] and not e["all_pulses_applied"]
               for e in bundle["episodes"] if force):
            raise ValueError("Missing verified DexMV perturbation")
        rows[c, cap, force] = bundle["summary"]
    if len(rows) != info["cases"]:
        raise ValueError("DexMV course incomplete")
    result = []
    for select in protocol["selection"]:
        for method in METHODS:
            c, cap = select[method], select["cap"]
            res = rows[c, cap, 9.6]
            result.append(dict(method=method, cap=cap, candidate=c, n=res["n"],
                nominal=rows[c, 0., 0.]["nominal"], recovery=res["recovery"],
                zero_recovery=rows[c, 0., 9.6]["recovery"], max_requested_rad=res["max_requested_rad"]))
    return result, info


def plot_results(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    group = {(row["cap"], row["method"]): row for row in rows if row["context"] == "all"}
    methods = (("original", "Original reference", "#465a75", "o"),
               ("pooled", "Learned, budget-independent", "#c5762b", "s"),
               ("phase", "Budget + stage risk", "#974a8d", "x"),
               ("phase_guard", "Budget + stage risk + nominal guard", "#13806c", "D"))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for name, label, color, marker in methods:
        samples = [group[cap, name] for cap in EVAL_CAPS]
        for axis, key in zip(axes, ("success", "clipped"), strict=True):
            axis.plot(EVAL_CAPS, [100. * x[key] / x["cases"] for x in samples], marker=marker,
                      color=color, label=label, linewidth=1.55, markersize=5)
    for axis, title in zip(axes, ("Strict recovery", "Episodes with a clipped joint command"), strict=True):
        axis.set(xscale="log", xlabel="Joint correction cap (rad)", ylabel="Percent of held-out episodes", title=title)
        axis.set_xticks(EVAL_CAPS, [f"{cap:g}" for cap in EVAL_CAPS])
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(output/"heldout_by_cap.png", dpi=170)
    plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dexmv-folder", type=Path, default=STUDY/"dexmv_test")
    args = p.parse_args()
    lock, lock_sha = check_freeze(STUDY/"rankers")
    data, actual, selections = read_test(STUDY, lock, lock_sha)
    rows = summarize(data)
    comparisons = [paired(data, cap, method) for cap in EVAL_CAPS
                   for method in ("original", "robust_fixed", *FITS[:-1], "selected_zero")]
    comparisons.extend(paired(data, cap, method, "phase_guard") for cap in EVAL_CAPS
                       for method in ("original", "pooled", "phase"))
    transfer_rows, transfer_info = transfer(args.dexmv_folder)
    transfer_info["directory"] = str(args.dexmv_folder)
    costs = {}
    for name in ("train-data", "valid-data", "tight-train-data", "tight-valid-data"):
        costs[name] = json.loads((STUDY/name/"complete.json").read_bytes())
    ppo = {seed: json.loads((STUDY/f"ppo_{seed}"/"summary.json").read_bytes()) for seed in (701, 702, 703)}
    ranking = json.loads((STUDY/"rankers"/"rankers.json").read_bytes())
    changed = {name: sum(len({s[method] for s in lock["selections"][str(fit)] if s["context"] == ctx}) > 1
                         for fit, ctx in product(FIT_SEEDS, TEST)) for name, method in
               (("full", "phase"), ("budget", "budget"), ("guard", "phase_guard"))}
    args.output.mkdir(parents=True)
    csv_write(args.output/"heldout.csv", rows)
    csv_write(args.output/"selected_candidates.csv", selections)
    csv_write(args.output/"dexmv.csv", transfer_rows)
    save_json(args.output/"results.json", dict(lock_sha256=lock_sha, physical_test_episodes=actual,
              context_cap_changes=changed, paired=comparisons, transfer=transfer_info, aggregate=rows,
              labels=ranking["training_labels"], prep_cost=costs, ppo=ppo))
    plot_results(args.output, rows)
    print(json.dumps(dict(physical_test_episodes=actual, labels=ranking["training_labels"],
                         context_cap_changes=changed, dexmv=transfer_info), indent=2), flush=True)


if __name__ == "__main__":
    main()
