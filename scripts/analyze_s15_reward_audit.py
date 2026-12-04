"""Reconstruct the actual S05 reward on saved development evaluation traces."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decompose(trace, pad_weight, height_weight):
    active = trace["active"].astype(bool)
    alive = trace["alive"].astype(bool)
    clean = (trace["substep_forbidden"] == 0) & (trace["substep_penetration"] <= .003)
    pair = trace["pad_pair"] > 0
    reconstructed_pair = (trace["pad_audit"][...,:2] > 0).all(-1) & ~(trace["pad_audit"][...,2:4] > 0).any(-1)
    if not np.array_equal(pair[active], reconstructed_pair[active]):
        raise ValueError("Saved pad criterion disagrees with contact audit")
    retention = np.where(pair & clean & (trace["released"] > 0) & alive,
        np.exp(-np.maximum(trace["spawn_z"]-trace["cube_z"],0)/.005),0)
    components = dict(stable=15.*(trace["hold"] > 0),
        terminal=-50.*~alive, potential=pad_weight*trace["pad_audit"][...,4:].mean(-1),
        height=height_weight*retention)
    components = {key:np.where(active,value*.05,0) for key,value in components.items()}
    error = np.abs(sum(components.values())-trace["reward"])
    if not np.isfinite(error).all() or error.max() > 2e-6:
        raise ValueError("Reward reconstruction failed; do not infer a component breakdown")
    return components,float(error.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    config_path,summary_path = args.run/"run_config.json",args.run/"summary.json"
    config,summary = [json.loads(p.read_text()) for p in (config_path,summary_path)]
    if config["method"] != "guided" or config["s15"]["stage"] != "base" or summary["status"] != "completed":
        parser.error("Require a completed BC+PPO base run")
    root = Path(__file__).resolve().parents[1]
    env_source = root/"scripts/orca_s05_env.py"
    if digest(env_source) != config["source_sha256"][env_source.name]:
        raise ValueError("Reward source changed from recorded run")
    sources = [config_path,summary_path,env_source,Path(__file__)]
    rows,aggregate = [],[]
    for measured in summary["rows"]:
        directory = args.run/f"step_{measured['step']:09d}"
        packet_path,episodes_path = directory/"preview_trajectories.npz",directory/"episodes.json"
        with np.load(packet_path,allow_pickle=False) as packet:
            trace = {key:packet[key] for key in packet.files}
        episodes = json.loads(episodes_path.read_text())
        n = len(trace["active"])
        if not n or trace["active"].shape[1] != 800:
            raise ValueError("Unexpected preview length")
        if any(episodes[i]["seed"] != config["eval_start"]+i or not 161000 <= episodes[i]["seed"] < 161032 for i in range(n)):
            raise ValueError("Only saved development cases allowed")
        if np.any(trace["applied_force"]):
            raise ValueError("This diagnosis concerns nominal, not perturbed reward")
        components,error = decompose(trace,config["pad_shaping"],config["height_weight"])
        local = []
        for i in range(n):
            released = trace["active"][i].astype(bool) & (trace["released"][i] > 0)
            if not released.any():
                raise ValueError("Preview never reached release")
            row = dict(step=measured["step"],seed=episodes[i]["seed"],
                success30=episodes[i]["success30"],actual_return=float(trace["reward"][i].sum()),
                **{key+"_return":float(value[i].sum()) for key,value in components.items()},
                valid_pad_sec=float(np.sum((trace["hold"][i]>0)&released)*.05),
                longest_valid_pad_sec=episodes[i]["pad_hold_sec"],
                longest_broad_hold_sec=episodes[i]["broad_hold_sec"],
                nonpad_fraction=float((trace["pad_audit"][i,released,2:4]>0).any(-1).mean()),
                missing_good_pad_fraction=float((~(trace["pad_audit"][i,released,:2]>0).all(-1)).mean()),
                peak_force_n=float(trace["substep_force_peak"][i].max()),reward_max_error=error)
            rows.append(row)
            local.append(row)
        aggregate.append(dict(step=measured["step"],all_callback_success30=measured["success30"],
            preview_cases=n,**{key:float(np.mean([r[key] for r in local])) for key in local[0] if key not in ("step","seed")}))
        sources.extend((packet_path,episodes_path))
    args.output.mkdir(parents=True,exist_ok=False)
    for name,data in (("cases.csv",rows),("aggregate.csv",aggregate)):
        with (args.output/name).open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    report = dict(scope="Post hoc saved nominal development traces, no policy update or new evaluation",
        run=str(args.run),rows=aggregate,
        caveats=["Preview only covers first four cases; callback success covers all eight",
            "Deterministic evaluation return is not PPO stochastic training return",
            "Non-pad contact and missing good-pad contact can overlap; fractions are not disjoint",
            "Reward association alone does not establish cause of policy drift"],
        source_sha256={str(p):digest(p) for p in sources})
    (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps([r for r in aggregate if r["step"] in (0,40960,61440,81920,163840)]),flush=True)


if __name__ == "__main__":
    main()
