"""Freeze the E1 development choices for E2, preserving all calibration data."""

from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import yaml

from s13_runtime import OUT, write_json, digest


def main():
    folders=[OUT/"E1"]+[OUT/f"E1_push_extension{x}" for x in ("","2","3","4")]
    for folder in folders:
        if not (folder/"summary.json").exists():raise RuntimeError(f"Incomplete calibration: {folder}")
    data=pd.concat([pd.read_csv(p/"disturbance_calibration.csv") for p in folders],ignore_index=True)
    noise=pd.read_csv(OUT/"E1/analysis/noise_summary.csv")
    tasks={}
    for task,push,friction,sigma in (("S07",9.6,[.9,1.1],.01),("S08",38.4,[.8,1.1],.03)):
        group=data[(data.task==task)&(data.push==push)]
        alltask=data[data.task==task]
        if not (alltask.maintained.any() and alltask.recovered.any() and alltask.dropped.any()):
            raise RuntimeError("Calibration lacks a maintain/recover/fail mixture")
        measured=noise[(noise.task==task)&(noise.method=="residual")&(noise["std"]==.03)].iloc[0]
        tasks[task]=dict(probe_latent_norm=float(.03*np.sqrt(17)),
            probe_reference_std=.03,measured_reference_target_rms_rad=float(measured.target_rms_rad),
            probe_reason="Middle tested residual noise scale; a single unit-direction perturbation has the Gaussian's expected latent L2 norm, not per-joint std.",
            anchor_conditions=dict(normal={},slip=dict(push=push),post_push=dict(push=push)),
            push_evidence=dict(n=len(group),maintained=int(group.maintained.sum()),
                recovered=int(group.recovered.sum()),post_event_success=int(group.post_event_success.sum()),dropped=int(group.dropped.sum())),
            candidate_training=dict(scalar_std=sigma,friction_range=friction,push_force_range=[0.,push],
                push_start_range=[10.,10.],duration=.2,horizontal_direction_range=[0.,float(2*np.pi)],mass_scale=1.,
                mixture=dict(nominal=.25,friction_only=.25,push_only=.5),
                status="not yet trained; verify shared DR in ISO before any mechanism comparison"),
            held_out=dict(friction=.85 if task=="S07" else .7,
                push_force_range=[10.8,12.] if task=="S07" else [40.8,43.2],
                combinations="same unseen friction + unseen push; not executed or used in selection",
                mass_secondary=1.5),
            limitations="Development pilot. Static-friction early failures and dynamic-push recovery are separate mechanisms; high forces are simulator stress tests, not hardware guarantees.")
    protocol=dict(schema=1,status="frozen_for_E2",created_at=datetime.now(timezone.utc).isoformat(),
        tasks=tasks,actor_inputs="unchanged frozen actor observations; no friction, mass, future push, or branch labels",
        observation=dict(actor_dim=123,critic_dim=140,history_len=1,tactile_actor_enabled=True),
        recovery=dict(deadline_sec=3.,consecutive_valid_sec=2.,event_output_steps=[201,202,203,204],
            original_success="original 30s continuous task and final contact, separately retained",
            genuine_recovery="common failed-but-alive snapshots only; maintain is not recover"),
        source_files={str(p.relative_to(OUT)):digest(p) for folder in folders
            for p in (folder/"disturbance_calibration.csv",folder/"throughput.csv")},
        untouched_final_test=True)
    target=OUT/"E1/disturbance_protocol.yaml"
    if target.exists():raise FileExistsError(target)
    target.write_text(yaml.safe_dump(protocol,sort_keys=False))
    write_json(OUT/"E1/seed_split.json",dict(
        environment_audit=list(range(131000,131004)),calibration=list(range(132000,132016)),
        anchor_acquisition=list(range(133000,133256)),independent_direction_validation=list(range(134000,134256)),
        training=[135001,135002,135003],final_held_out=list(range(139000,139064)),
        direction_seeds="acquisition seed + category offset + 10000 * accepted anchor index",
        timing_microbenchmark_seed_range=[136000,136999],held_out_executed=False))
    print(json.dumps(tasks,indent=2))


if __name__=="__main__":main()
