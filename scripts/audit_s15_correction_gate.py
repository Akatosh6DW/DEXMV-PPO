"""Audit whether a saved corrective policy could act before the disturbance."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(run, step):
    config_path = run/"run_config.json"
    config = json.loads(config_path.read_text())
    if config["s15"]["stage"] != "adapt":
        raise ValueError("Require the added correction branch")
    folder = run/f"step_{step:09d}"
    trace_path,episode_path = folder/"push960_preview.npz",folder/"push960_episodes.json"
    episodes = json.loads(episode_path.read_text())
    with np.load(trace_path,allow_pickle=False) as packet:
        trace = {key:packet[key] for key in packet.files}
    rows = []
    for i in range(len(trace["active"])):
        seed = episodes[i]["seed"]
        if seed != config["eval_start"]+i or not 161000 <= seed < 161032:
            raise ValueError("Only saved development previews allowed")
        active = trace["active"][i].astype(bool)
        time = trace["input_time"][i]
        gate = trace["motion_latch"][i]
        pre = active & (time < 10.)
        window = pre & (time >= 3.)
        opened = np.flatnonzero(active & (gate > 0))
        eligible = bool(trace["alive"][i,199] and trace["hold"][i,199] > 0)
        if eligible != episodes[i]["pre_event_valid"]:
            raise ValueError("Eligibility record differs from trace")
        if np.any(trace["applied_force"][i,pre]):
            raise ValueError("Unexpected earlier disturbance")
        shut = bool(np.all(gate[pre] == 0))
        if shut and (np.any(trace["correction_requested"][i,pre]) or np.any(trace["correction_realized"][i,pre])):
            raise ValueError("A closed gate changed requested or realized correction")
        rows.append(dict(job=run.name,step=step,seed=seed,pre_event_valid=eligible,
            reached_pre_event=bool(trace["alive"][i,199]),gate_closed_entire_pre_event=shut,
            first_nonzero_gate_input_sec=float(time[opened[0]]) if len(opened) else None,
            gate_open_fraction_3_to_10=float((gate[window]>0).mean()) if window.any() else None,
            gate_max_3_to_10=float(gate[window].max()) if window.any() else None,
            cannot_correct_observed_pre_event_failure=shut and not eligible))
    return rows,{str(p):digest(p) for p in (config_path,trace_path,episode_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--step",type=int,default=0)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    rows,sources = [],{}
    for run in args.runs:
        measured,hashes = inspect(run,args.step)
        rows.extend(measured)
        sources.update(hashes)
    root = Path(__file__).resolve().parents[1]
    for path in (Path(__file__),root/"scripts/s15_controllers.py",root/"scripts/run_s14_motion_residual.py"):
        sources[str(path)] = digest(path)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"cases.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(scope="Completed saved callbacks, not necessarily completed training; no new rollout",
        rows=rows,source_sha256=sources,
        limitation="Only stored previews, not all evaluation cases. Does not claim all gates are always closed.")
    (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(rows),flush=True)


if __name__ == "__main__":
    main()
