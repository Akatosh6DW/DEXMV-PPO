"""Explain measured pre-push posture changes, without evaluating or retuning a policy."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--step",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    config_path = args.run/"run_config.json"
    config = json.loads(config_path.read_text())
    if config["method"] != "guided" or config["s15"]["stage"] != "base" or args.step <= 0:
        parser.error("Require a measured BC+PPO base checkpoint")
    reference_path = Path(config["reference"])
    model_path = Path(config["model"])
    if digest(reference_path) != config["reference_sha256"] or digest(model_path) != config["model_sha256"]:
        raise ValueError("Changed model/reference")
    with np.load(reference_path,allow_pickle=False) as packet:
        if packet["time"][-1] >= 6.:
            raise ValueError("The measured interval must follow the reference endpoint")
        reference = packet["ctrl"][-1]
    names = [node.get("name") for node in ET.parse(model_path).getroot().find("actuator")]
    paths = [args.run/f"step_{step:09d}/push960_preview.npz" for step in (0,args.step)]
    episodes_paths = [p.with_name("push960_episodes.json") for p in paths]
    traces = []
    for path in paths:
        with np.load(path,allow_pickle=False) as packet:
            traces.append({k:packet[k] for k in packet.files})
    first,last = traces
    if first["ctrl"].shape != last["ctrl"].shape or first["ctrl"].shape[2] != len(names):
        raise ValueError("Trace dimensions differ")
    np.testing.assert_array_equal(first["obs"][:,0],last["obs"][:,0])
    window = slice(120,200)
    for trace in traces:
        np.testing.assert_allclose(trace["input_time"][:,window],
            np.broadcast_to(np.arange(120,200)*.05,trace["input_time"][:,window].shape),atol=1e-6)
        np.testing.assert_array_equal(trace["applied_force"][:,:200],0)
        if not trace["alive"][:,window].all():
            raise ValueError("A case did not reach the entire pre-push window")
    episodes = [json.loads(p.read_text()) for p in episodes_paths]
    old,new = first["ctrl"][:,window].mean(1),last["ctrl"][:,window].mean(1)
    joints,cases = [],[]
    for i in range(len(old)):
        seed = episodes[0][i]["seed"]
        if seed != episodes[1][i]["seed"] or not 161000 <= seed < 161032:
            raise ValueError("Require paired development cases")
        offset = new[i]-reference
        delta = new[i]-old[i]
        for j,name in enumerate(names):
            joints.append(dict(seed=seed,actuator=name,initial_ctrl_rad=float(old[i,j]),
                current_ctrl_rad=float(new[i,j]),reference_endpoint_rad=float(reference[j]),
                offset_from_reference_rad=float(offset[j]),outside_residual_tube=bool(abs(offset[j])>.080001)))
        cases.append(dict(seed=seed,ctrl_delta_rms_rad=float(np.sqrt(np.mean(delta**2))),
            ctrl_delta_max_rad=float(np.max(np.abs(delta))),
            initial_prepush_peak_force_n=float(first["substep_force_peak"][i,window].max()),
            current_prepush_peak_force_n=float(last["substep_force_peak"][i,window].max()),
            height_change_mm=float(1000*(last["cube_z"][i,window].mean()-first["cube_z"][i,window].mean())),
            outside_tube_joint_count=int(np.sum(np.abs(offset)>.080001))))
    args.output.mkdir(parents=True,exist_ok=False)
    for name,rows in (("cases.csv",cases),("joint_targets.csv",joints)):
        with (args.output/name).open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(scope="intermediate developmental trace diagnosis; no training or held-out evaluation",
        run=str(args.run),step=args.step,cases=cases,residual_bound_rad=.08,
        input_time_window_sec=[6.,10.],output_time_window_sec=[6.05,10.],
        limitation="Posture/force association is not a causal proof that the residual bound causes failure",
        sources={str(p):digest(p) for p in [*paths,*episodes_paths,config_path,reference_path,model_path,Path(__file__)]})
    (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(cases),flush=True)


if __name__ == "__main__":
    main()
