"""Audit registered S17 checkpoints and summarize complete paired curves."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from analyze_s15_curves import curve_statistics
from analyze_s15_registered import case_auc, holm, paired_inference
from evaluate_s17_effective_friction import protocol as effective_protocol, protocol_path as effective_protocol_path
from probe_s17_ball import save_json
from run_s17_formal import (RUN, eval_tasks, load_protocol, read_json, sha, validate_job)
from s17_ball import DT, END_SEC, MAX_FORCE, MAX_PENETRATION, MAX_STRAIN
from s17_formal_control import (BASE_EVAL, COURSE, COURSE_STEPS, HELDOUT, MATERIAL, MATERIALS,
                                METHODS, PUSH_EVAL, REPLICATES, SINGLE, compound_schedule)

METRICS = dict(nominal="delivery", single="sustained", compound="sustained")
SCORES = ("delivery", "strict_hold", "sustained", "full_quality", "lifted", "numerical_ok")
COLORS = dict(pure="#61687c", bc="#af5b30", residual="#1e797e")
LABELS = dict(pure="PPO", bc="BC + PPO", residual="Reference + residual PPO")


def line_curves(arrays, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(len(MATERIALS), 3, figsize=(13, 6.7), layout="constrained")
    for i, material in enumerate(MATERIALS):
        for j, (stage, score, steps, change, title) in enumerate((
                ("base","nominal",BASE_EVAL,False,"Nominal acquisition"),
                ("adapt","single",PUSH_EVAL,False,"Sustained after push"),
                ("adapt","single",PUSH_EVAL,True,"Gain over zero branch"))):
            ax = axes[i,j]
            for method in METHODS:
                values = arrays[material,method,stage,score].mean(axis=-1)
                if change:
                    values = values-values[:,:1]
                x = np.asarray(steps)/1000
                ax.plot(x, values.T, color=COLORS[method], alpha=.19, linewidth=.8)
                ax.plot(x, values.mean(axis=0), "o-", color=COLORS[method],
                        label=LABELS[method], markersize=3.5)
            if change:
                ax.axhline(0, color=".6", linewidth=.8)
                ax.set(ylim=(-1.02,1.02))
            else:
                ax.set(ylim=(-.03,1.03))
            ax.set(title=f"{material.capitalize()} · {title}", xlabel="PPO interactions in stage (thousands)",
                   ylabel="Change in pass fraction" if change else "Pass fraction")
            ax.grid(alpha=.18)
    axes[0,0].legend(loc="best", frameon=False, fontsize=8)
    figure.savefig(output/"heldout_curves.png", dpi=170)
    plt.close(figure)


def audit_episodes(directory, material, condition):
    rows = read_json(directory/"episodes.json")
    summary = read_json(directory/"summary.json")
    if summary["count"] != len(HELDOUT) or [row["seed"] for row in rows] != list(HELDOUT):
        raise ValueError(f"Different evaluation cases in {directory}")
    for field in SCORES:
        observed = [row[field] for row in rows]
        if any(type(value) is not bool for value in observed) or summary[field] != np.mean(observed):
            raise ValueError(f"{field} disagrees with the episodes in {directory}")

    plans = {"nominal": (), "single": ((*SINGLE, None),), "compound": compound_schedule(material)}
    planned = plans[condition]
    for row in rows:
        full = row["survived"] and np.isclose(row["simulated_sec"], END_SEC)
        strict = full and row["terminal_hold_sec"] >= 3.-1e-8
        events = row["events"]
        if len(events) != len(planned):
            raise ValueError(f"Different event schedule in {directory}, seed {row['seed']}")
        for event, (start, duration, force) in zip(events, planned):
            measured = np.asarray(event["force_world_n"])
            force_matches = (np.isclose(np.linalg.norm(measured), MATERIAL[material]["push"])
                             and measured[2] == 0.) if force is None else np.allclose(measured, force)
            recovery = event["recovery_sec"]
            if (not force_matches or not np.isclose(event["start_sec"], start*DT)
                or not np.isclose(event["duration_sec"], duration*DT)
                or (recovery is not None and not 0. <= recovery <= .6 + 1e-8)
                or event["sustained"] != (event["ready"] and event["applied"] and recovery is not None)):
                raise ValueError(f"Invalid pulse or recovery in {directory}, seed {row['seed']}")
        quality = row["full_quality"]
        violates = (row["peak_force_n"] > MAX_FORCE or row["peak_penetration_m"] > MAX_PENETRATION
                    or row["peak_strain"] > MAX_STRAIN or row["min_volume_ratio"] <= .05
                    or row["post_release_forbidden_force_n"] >= .02)
        sustained = bool(full and quality and events and all(event["sustained"] for event in events))
        if ((quality and violates) or row["strict_hold"] != strict
            or row["delivery"] != (strict and quality) or row["sustained"] != sustained):
            raise ValueError(f"Invalid delivery or sustained score in {directory}, seed {row['seed']}")
    return rows


def audit_material(material, protocol):
    folder = RUN/material
    lock_path = folder/"evaluation_lock.json"
    lock, finish = map(read_json,(lock_path,folder/"evaluation_complete.json"))
    tasks = list(eval_tasks(material))
    if (lock["protocol_sha256"]!=sha(RUN/"protocol.json") or lock["heldout"]!=list(HELDOUT)
            or finish["lock_sha256"]!=sha(lock_path) or finish["conditions"]!=len(tasks)
            or finish["cases"]!=len(tasks)*len(HELDOUT) or lock["named_cases"]!=[task[0] for task in tasks]):
        raise ValueError(f"Evaluation lock or condition grid mismatch for {material}")
    for name, digest in lock["weights"].items():
        if sha(RUN/name)!=digest:
            raise ValueError(f"Evaluation checkpoint changed: {name}")
    for job, config in protocol["jobs"].items():
        if job.startswith(material+"/"):
            validate_job(job, config)
            registered = config["commands"]
            recorded = read_json(RUN/job/"config.json")
            for field in ("material","method","seed","steps","output","parent","init","dataset","course"):
                flag = "--"+field
                if flag in registered and str(recorded[field]) != registered[registered.index(flag)+1]:
                    raise ValueError(f"Recorded training differs from the registered command: {job}, {field}")
            if bool(recorded["incremental"]) != ("--incremental" in registered):
                raise ValueError(f"Recorded action transform differs: {job}")
    episodes, paths = {}, {}
    for name, condition, _, checkpoint, parent, _, _ in tasks:
        case = folder/"heldout"/name
        evidence = case/"episodes.json"
        rows = audit_episodes(case, material, condition)
        if parent is not None:
            for r in rows:
                if max(r.get("requested_max_rad",0.),r.get("realized_max_rad",0.)) > .080001:
                    raise ValueError(f"Correction exceeded its limit in {case}")
        episodes[name]=rows
        paths[name]=dict(episodes_sha256=sha(evidence),checkpoint_sha256=sha(checkpoint) if checkpoint else None,
                          parent_sha256=sha(parent) if parent else None)
    adjusted = folder/"heldout_effective_friction"
    complete = read_json(adjusted/"complete.json")
    if (read_json(effective_protocol_path())!=effective_protocol() or
        complete["protocol_sha256"]!=sha(effective_protocol_path()) or
        complete["weight_lock_sha256"]!=sha(lock_path) or
        complete["conditions"]!=sum(task[1]=="compound" for task in tasks)):
        raise ValueError(f"Effective friction protocol mismatch: {material}")
    for name, condition, *_ in tasks:
        if condition!="compound":
            continue
        evidence = adjusted/name/"episodes.json"
        episodes["effective/"+name] = audit_episodes(evidence.parent, material, condition)
        paths["effective/"+name]=dict(paths[name],episodes_sha256=sha(evidence))
    return episodes, paths


def summarize_endpoint(episodes):
    result = dict(count=len(episodes), **{key:sum(row[key] for row in episodes) for key in SCORES},
        force_limit_exceeded=sum(row["peak_force_n"] > MAX_FORCE for row in episodes),
        penetration_limit_exceeded=sum(row["peak_penetration_m"] > MAX_PENETRATION for row in episodes),
        strain_limit_exceeded=sum(row["peak_strain"] > MAX_STRAIN for row in episodes),
        volume_limit_exceeded=sum(row["min_volume_ratio"] <= .05 for row in episodes),
        inverted=sum(row["min_volume_ratio"] <= 0 for row in episodes),
        forbidden_only_exceeded=sum(not row["full_quality"] and row["peak_force_n"] <= MAX_FORCE
            and row["peak_penetration_m"] <= MAX_PENETRATION and row["peak_strain"] <= MAX_STRAIN
            and row["min_volume_ratio"] > .05 for row in episodes),
        peak_force_n=max(row["peak_force_n"] for row in episodes),
        peak_strain=max(row["peak_strain"] for row in episodes))
    if "requested_max_rad" in episodes[0]:
        result.update(requested_max_rad=max(row["requested_max_rad"] for row in episodes),
            realized_max_rad=max(row["realized_max_rad"] for row in episodes),
            saturated_fraction=float(np.mean([row["saturated_fraction"] for row in episodes])))
    result["events"] = []
    for phase in zip(*(row["events"] for row in episodes)):
        recovered = [event["recovery_sec"] for event in phase if event["sustained"]]
        result["events"].append(dict(ready=sum(event["ready"] for event in phase),
            applied=sum(event["applied"] for event in phase), sustained=len(recovered),
            recovery_median_sec=float(np.median(recovered)) if recovered else None))
    return result


def analyze_material(material, episodes):
    arrays, per_run, quality, comparisons = {}, [], [], []
    phase_sets = (("base", BASE_EVAL),("adapt", PUSH_EVAL))
    zero_branch = []
    for method in METHODS:
        for stage, steps in phase_sets:
            for condition in ("nominal","single"):
                column = METRICS[condition]
                scores = []
                for repeat in REPLICATES:
                    bank = [episodes[f"{method}_s{repeat}_{stage}/{step:09d}/{condition}"] for step in steps]
                    scores.append([[row[column] for row in batch] for batch in bank])
                    for step, batch in zip(steps,bank):
                        quality.append(dict(material=material, method=method, stage=stage, repeat=repeat,
                            step=step, condition=condition, count=len(batch), success=sum(r[column] for r in batch),
                            strict=sum(r["strict_hold"] for r in batch), full_quality=sum(r["full_quality"] for r in batch),
                            force_max_n=max(r["peak_force_n"] for r in batch),
                            strain_max=max(r["peak_strain"] for r in batch), inversion=sum(r["min_volume_ratio"]<=0 for r in batch),
                            penetration_max_m=max(r["peak_penetration_m"] for r in batch),
                            saturated_fraction=float(np.mean([r.get("saturated_fraction",0.) for r in batch]))))
                    per_run.append(dict(material=material, method=method, stage=stage, repeat=repeat,
                       condition=condition, **curve_statistics(steps,np.asarray(scores[-1]).mean(axis=1))))
                arrays[material,method,stage,condition]=np.asarray(scores,int)
        for condition in ("nominal","single"):
            same = arrays[material,method,"base",condition][:,-1]==arrays[material,method,"adapt",condition][:,0]
            zero_branch.append(dict(method=method,condition=condition,matched=int(same.sum()),total=int(same.size)))
    for stage, condition, subtract in (("base","nominal",False),("adapt","single",True)):
        steps = dict(phase_sets)[stage]
        benchmark = case_auc(steps,arrays[material,"pure",stage,condition],subtract_start=subtract)
        for method in METHODS[1:]:
            proposed = case_auc(steps,arrays[material,method,stage,condition],subtract_start=subtract)
            comparisons.append(dict(method=method,stage=stage,
                                        **paired_inference(proposed-benchmark)))
    for comparison, adjusted in zip(comparisons, holm([c["exact_seed_sign_p"] for c in comparisons])):
        comparison["holm_p"]=adjusted

    def paired(name, cases, key):
        data = np.asarray([[row[key] for row in episodes[case]] for case in cases],int)
        return dict(name=name,successes=data.sum(axis=-1).tolist(),mean=float(data.mean()))

    coupling, reference, course, complex_transfer, sphere_only_control = [], [], [], [], []
    endpoints = {}
    for method in METHODS:
        for stage, steps in phase_sets:
            for condition in METRICS:
                prefix = "effective/" if condition=="compound" else ""
                rows = [row for i in REPLICATES for row in
                        episodes[f"{prefix}{method}_s{i}_{stage}/{steps[-1]:09d}/{condition}"]]
                endpoints[f"{method}/{stage}/{condition}"] = summarize_endpoint(rows)
            coupling.append(paired(f"{method}/{stage}/nominal",
                [f"{method}_s{i}_{stage}/{steps[-1]:09d}/nominal" for i in REPLICATES],"delivery"))
            coupling.append(paired(f"{method}/{stage}/single",
                [f"{method}_s{i}_{stage}/{steps[-1]:09d}/single" for i in REPLICATES],"sustained"))
            complex_transfer.append(paired(f"{method}/{stage}",
                [f"effective/{method}_s{i}_{stage}/{steps[-1]:09d}/compound" for i in REPLICATES],"sustained"))
            sphere_only_control.append(paired(f"{method}/{stage}",
                [f"{method}_s{i}_{stage}/{steps[-1]:09d}/compound" for i in REPLICATES],"sustained"))
    for mode in ("reference","linear_reference"):
        for condition, field in METRICS.items():
            prefix = "effective/" if condition=="compound" else ""
            reference.append(paired(f"{mode}/{condition}",[f"{prefix}{mode}/{condition}"],field))
    for mode in ("course","matched"):
        for level in range(len(COURSE)):
            course.append(dict(steps=(level+1)*COURSE_STEPS, **paired(f"{mode}/{level}",
                [f"{mode}_s{i}_p{level}/nominal" for i in REPLICATES],"delivery")))
    return arrays, dict(main_comparisons=comparisons, final=coupling, zero_branch_equivalence=zero_branch,
                        compound=complex_transfer, compound_sphere_parameter_only=sphere_only_control,
                        reference=reference, course=course, endpoint_diagnostics=endpoints), per_run, quality


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RUN/"analysis")
    args=parser.parse_args()
    protocol=load_protocol()
    arrays, results, hashes, per_run, quality = {}, {}, {}, [], []
    for material in MATERIALS:
        episodes, hashes[material]=audit_material(material,protocol)
        a, summary, curves, condition_rows=analyze_material(material,episodes)
        arrays.update(a)
        results[material]=summary
        per_run.extend(curves)
        quality.extend(condition_rows)
    args.output.mkdir(parents=True,exist_ok=True)
    budgets = {}
    for material in MATERIALS:
        jobs = {k:v for k,v in protocol["jobs"].items() if k.startswith(material+"/")}
        values = list(jobs.values())
        completed = [read_json(RUN/job/"summary.json")["rows"] for job in jobs]
        budgets[material] = dict(online_main=sum(j["steps"] for j in values if j["stage"] in ("base","adapt")),
            online_curriculum=sum(j["steps"] for j in values if j["stage"] in ("course","matched")),
            teacher=read_json(RUN/material/"teacher/manifest.json"), supervised_updates=12_000,
            summed_training_and_callback_wall_sec=sum(rows[-1]["elapsed_sec"] for rows in completed),
            callback_control_steps=round(sum(row.get(f"{condition}_count",0)*row.get(f"{condition}_mean_sim_steps",0)
                for rows in completed for row in rows for condition in ("nominal","single","course"))),
            development_episodes=sum(int(row.get(f"{condition}_count",0))
                for rows in completed for row in rows for condition in ("nominal","single","course")),
            heldout_episodes=read_json(RUN/material/"evaluation_complete.json")["cases"],
            effective_friction_episodes=len(effective_protocol()["cases"][material])*len(HELDOUT))
    save_json(args.output/"results.json",dict(materials=results,budgets=budgets,
        protocol_sha256=sha(RUN/"protocol.json"),sources=hashes))
    write_csv(args.output/"curves.csv",per_run)
    write_csv(args.output/"quality.csv",quality)
    line_curves(arrays,args.output)
    print(json.dumps({k:{field:v[field] for field in ("final","compound","course")}
                      for k,v in results.items()},indent=2))


if __name__=="__main__":
    main()
