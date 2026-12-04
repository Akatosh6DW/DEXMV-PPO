"""Paired training-seed inference over registered, complete held-out curves."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from analyze_s15_curves import curve_statistics
from evaluate_s15_registered import checkpoint_steps, locked_evaluation
from run_s15_registered import OUT, digest


METHODS = ("ppo", "guided", "residual")


def case_auc(steps, outcomes, subtract_start=False):
    steps, outcomes = np.asarray(steps, float), np.asarray(outcomes, float)
    if (outcomes.ndim != 3 or outcomes.shape[1] != len(steps) or len(steps) < 2
            or steps[0] != 0 or not np.isfinite(steps).all() or not np.all(np.diff(steps) > 0)
            or not np.isfinite(outcomes).all() or not np.isin(outcomes, [0,1]).all()):
        raise ValueError("Require repeated measured Boolean trajectories on an ordered step grid")
    area = np.sum(np.diff(steps)[None,:,None]*(outcomes[:,:-1]+outcomes[:,1:])/2, axis=1)/steps[-1]
    return area-outcomes[:,0] if subtract_start else area


def paired_inference(difference, samples=5000):
    difference = np.asarray(difference, float)
    if difference.ndim != 2 or min(difference.shape) < 2 or not np.isfinite(difference).all():
        raise ValueError("Require paired independent training repeats and paired cases")
    seed_means = difference.mean(axis=1)
    observed = abs(seed_means.mean())
    permutations = [abs(np.mean(seed_means*np.asarray(signs)))
        for signs in itertools.product((-1,1), repeat=len(seed_means))]
    p = np.mean(np.asarray(permutations) >= observed-1e-14)
    rng = np.random.default_rng(20261119)
    # Cases are shared across repeats: resample the two crossed axes, not frames.
    ri = rng.integers(0, difference.shape[0], (samples, difference.shape[0]))
    ci = rng.integers(0, difference.shape[1], (samples, difference.shape[1]))
    boot = difference[ri[:,:,None], ci[:,None,:]].mean(axis=(1,2))
    return dict(mean_difference=float(seed_means.mean()), per_repeat_difference=seed_means.tolist(),
        exact_seed_sign_p=float(p), crossed_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),
        training_repeats=difference.shape[0], paired_cases=difference.shape[1])


def holm(values):
    values = np.asarray(values, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or ((values < 0)|(values > 1)).any():
        raise ValueError("Require probabilities")
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order]*(len(values)-np.arange(len(values)))))
    return adjusted.tolist()


def read_job(name, job, lock_sha):
    directory = OUT/"heldout"/name
    config = json.loads((directory/"config.json").read_text())
    summary = json.loads((directory/"summary.json").read_text())
    steps = checkpoint_steps(job["stage"])
    seeds = list(range(162000,162064))
    if (summary.get("status") != "completed" or config["evaluation_lock_sha256"] != lock_sha
            or config["registered_job"] != name or config["seeds"] != seeds
            or config["checkpoint_steps"] != steps or config["backend"] != "cpu"
            or config["conditions"] != ["nominal", "push960"]
            or len(summary["rows"]) != 2*len(steps)):
        raise ValueError("Incomplete or mismatched registered evaluation: "+name)
    sources = [directory/"config.json", directory/"summary.json"]
    result = {}
    for condition, metric in (("nominal","success30"), ("push960","clean_sustained_post_event_success")):
        values = []
        for step in steps:
            path = directory/f"step_{step:09d}"/condition/"episodes.json"
            episodes = json.loads(path.read_text())
            if [e["seed"] for e in episodes] != seeds or any(type(e[metric]) is not bool for e in episodes):
                raise ValueError("Episode identities or Boolean outcomes differ")
            measured = [e[metric] for e in episodes]
            row = [r for r in summary["rows"] if r["condition"] == condition and r["step"] == step]
            if len(row) != 1 or abs(row[0][metric]-np.mean(measured)) > 1e-12:
                raise ValueError("Summary differs from episode evidence")
            provenance = directory/f"step_{step:09d}"/condition/"provenance.json"
            if json.loads(provenance.read_text())["checkpoint_sha256"] != digest(OUT/name/f"step_{step:09d}/params.pkl"):
                raise ValueError("Checkpoint provenance differs")
            values.append(measured)
            sources.extend((path,provenance))
        result[condition] = np.asarray(values, bool)
    return result, {str(p):digest(p) for p in sources}


def plot_curves(arrays, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    colors = dict(ppo="#257589",guided="#ad6240",residual="#577f40")
    labels = dict(ppo="PPO",guided="BC + PPO",residual="Reference + residual PPO")
    specs = (("base","nominal",False,"Base: nominal 30s"),
             ("adapt","push960",False,"Adaptation: sustained push success"),
             ("adapt","push960",True,"Adaptation: gain from zero branch"))
    for ax,(stage,condition,gain,title) in zip(axes,specs):
        for method in METHODS:
            rates = arrays[stage,method,condition].mean(axis=2)
            if gain:
                rates = rates-rates[:,:1]
            steps = np.asarray(checkpoint_steps(stage))/1000
            for line in rates:
                ax.plot(steps,line,color=colors[method],alpha=.3,lw=.8)
            ax.plot(steps,rates.mean(axis=0),color=colors[method],marker="o",lw=2,label=labels[method])
        if gain:
            ax.axhline(0,color="#777777",lw=.8,linestyle="--")
        else:
            ax.set_ylim(-.03,1.03)
        ax.set(title=title,xlabel="Stage-specific online interactions (thousands)",
            ylabel="Success fraction change" if gain else "Success fraction")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,loc="best")
    fig.suptitle("Held-out cases: 3 paired training repeats, 64 shared cases; thin = repeat, thick = mean")
    fig.savefig(output/"heldout_curves.png",dpi=160)
    plt.close(fig)


def plot_total_budget(arrays, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"ppo": "PPO", "guided": "BC + PPO", "residual": "Reference + residual PPO"}
    colors = {"ppo": "#257589", "guided": "#ad6240", "residual": "#577f40"}
    base_steps = np.asarray(checkpoint_steps("base")) / 1000
    adapt_steps = base_steps[-1] + np.asarray(checkpoint_steps("adapt")) / 1000
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, condition, title in zip(axes, ("nominal", "push960"),
                                   ("Nominal strict grasp", "Sustained grasp after push")):
        for method in METHODS:
            for stage, steps, style in (("base", base_steps, "-"), ("adapt", adapt_steps, "--")):
                rates = arrays[stage, method, condition].mean(axis=2)
                for repeat in rates:
                    ax.plot(steps, repeat, style, color=colors[method], alpha=.23, lw=.8)
                ax.plot(steps, rates.mean(axis=0), style, color=colors[method], marker="o",
                        label=labels[method] if stage == "base" else None)
        ax.axvline(base_steps[-1], color=".45", lw=1, alpha=.6)
        ax.set(title=title, xlabel="Cumulative PPO interactions (thousands)",
               ylabel="Held-out success fraction", ylim=(-.03, 1.03))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Standalone base (solid) and added correction (dashed), 3 repeats × 64 shared cases")
    fig.savefig(output/"heldout_total_budget.png", dpi=160)
    plt.close(fig)


def transfer_results(jobs, lock_sha):
    from evaluate_s15_registered_series import audit_output

    cases, rows, hashes = {}, [], {}
    for name, job in jobs.items():
        evidence = audit_output(name, job, "transfer", lock_sha)
        hashes.update(evidence["source_sha256"])
        path = OUT/"heldout_transfer"/name/"episodes.json"
        episodes = json.loads(path.read_text())
        succeeded = np.array([e["clean_multi_event_success"] for e in episodes], dtype=int)
        qualified = np.array([e["planned_events"][0]["eligible"] for e in episodes], dtype=bool)
        complete_events = np.array([sum(e["sustained_to_next_event_or_end"] and e["pulse_fully_applied"]
                                        for e in episode["planned_events"]) for episode in episodes])
        cases[job["method"], job["stage"], job["repeat"]] = succeeded
        rows.append(dict(job=name, method=job["method"], stage=job["stage"], repeat=job["repeat"],
            cases=len(episodes), successes=int(succeeded.sum()), first_push_qualified=int(qualified.sum()),
            all_three_events_sustained=int(np.sum(complete_events == 3)),
            success_fraction=float(succeeded.mean()), peak_force_n=evidence["result"]["peak_force_n"]))
    changes = []
    for method in METHODS:
        diffs = np.stack([cases[method, "adapt", repeat] - cases[method, "base", repeat]
                          for repeat in (1, 2, 3)])
        changes.append(dict(method=method, gained_per_repeat=np.sum(diffs > 0, axis=1).tolist(),
            lost_per_repeat=np.sum(diffs < 0, axis=1).tolist(), **paired_inference(diffs)))
    return rows, changes, hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-transfer", action="store_true")
    args = parser.parse_args()
    manifest, lock_sha = locked_evaluation()
    groups, rows, hashes, quality = {}, [], {}, []
    for name, job in manifest["jobs"].items():
        measured, sources = read_job(name, job, lock_sha)
        hashes.update(sources)
        summary = json.loads((OUT/"heldout"/name/"summary.json").read_text())
        for item in summary["rows"]:
            quality.append(dict(job=name,stage=job["stage"],method=job["method"],repeat=job["repeat"],
                step=item["step"],condition=item["condition"],
                **{key:item.get(key) for key in ("success30","clean_sustained_post_event_success",
                    "pad_hold_sec","broad_hold_sec","forbidden_rate","max_penetration_m","peak_force_n")}))
        for condition, values in measured.items():
            groups.setdefault((job["stage"], job["method"], condition), []).append((job["repeat"],values))
            rows.append(dict(job=name, stage=job["stage"], method=job["method"], repeat=job["repeat"],
                condition=condition, **curve_statistics(checkpoint_steps(job["stage"]), values.mean(axis=1))))
    arrays = {}
    for key, records in groups.items():
        if sorted(r[0] for r in records) != [1,2,3]:
            raise ValueError("Need three independent registered repeats")
        arrays[key] = np.stack([values for _,values in sorted(records,key=lambda r:r[0])])
    comparisons = []
    for stage, condition, gain in (("base","nominal",False), ("adapt","push960",True)):
        baseline = case_auc(checkpoint_steps(stage), arrays[stage,"ppo",condition], gain)
        for method in METHODS[1:]:
            candidate = case_auc(checkpoint_steps(stage), arrays[stage,method,condition], gain)
            comparisons.append(dict(stage=stage, condition=condition, method=method,
                endpoint="gain_auc" if gain else "auc", **paired_inference(candidate-baseline)))
    for row, adjusted in zip(comparisons, holm([r["exact_seed_sign_p"] for r in comparisons])):
        row["holm_p"] = adjusted
    report = dict(scope="registered comparisons, only three independent training repeats",
        evaluation_lock_sha256=lock_sha, primary_comparisons=comparisons,
        caveats=["Minimum exact two-sided seed-level p is .25 with three repeats",
                 "Crossed bootstrap is descriptive with three training repeats; not 192 independent policies",
                 "Reference generation and BC cost are separate from online-step AUC"],
        source_sha256={**hashes,str(Path(__file__)):digest(Path(__file__))})
    if args.include_transfer:
        transfer_rows, changes, transfer_sources = transfer_results(manifest["jobs"], lock_sha)
        report["secondary_triple_push"] = changes
        report["source_sha256"].update(transfer_sources)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"primary_statistics.json").write_text(json.dumps(report,indent=2)+"\n")
    with (args.output/"per_repeat_curves.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output/"contact_quality.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(quality[0]))
        writer.writeheader()
        writer.writerows(quality)
    with (args.output/"measured_success_curves.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["stage","method","condition","repeat","step","successes","cases","rate"])
        writer.writeheader()
        for (stage,method,condition),values in arrays.items():
            for repeat in range(3):
                for i,step in enumerate(checkpoint_steps(stage)):
                    writer.writerow(dict(stage=stage,method=method,condition=condition,repeat=repeat+1,step=step,
                        successes=int(values[repeat,i].sum()),cases=values.shape[2],rate=float(values[repeat,i].mean())))
    if args.include_transfer:
        with (args.output/"triple_push_endpoints.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(transfer_rows[0]))
            writer.writeheader()
            writer.writerows(transfer_rows)
    plot_curves(arrays,args.output)
    plot_total_budget(arrays,args.output)
    print(json.dumps(comparisons),flush=True)


if __name__ == "__main__":
    main()
