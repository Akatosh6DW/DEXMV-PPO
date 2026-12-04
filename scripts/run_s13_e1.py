"""Development-only noise and one-factor disturbance calibration for S13."""

import argparse
import json
from pathlib import Path

import jax

from s13_runtime import OUT, ROOT, Runtime, episode, write_csv, write_json, digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"E1")
    parser.add_argument("--seeds",type=int,default=4)
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    jax.config.update("jax_default_matmul_precision","highest")
    jax.config.update("jax_pmap_shmap_merge",False)
    split=dict(environment_audit=list(range(131000,131004)),
        calibration=list(range(132000,132000+a.seeds)),
        anchor_acquisition=list(range(133000,133032)),
        independent_direction_validation=list(range(134000,134032)),
        training=[135001,135002,135003],final_held_out=list(range(139000,139064)),
        held_out_executed=False)
    write_json(a.output/"seed_split.json",split)
    conditions=[("nominal",{}),("friction_0.6",dict(friction=.6)),
        ("friction_0.8",dict(friction=.8)),("push_0.15",dict(push=.15)),
        ("push_0.3",dict(push=.3)),("push_0.6",dict(push=.6)),
        ("mass_2",dict(mass=2.))]
    write_json(a.output/"preregistered_grid.json",dict(
        stds=[0.,.01,.03,.1], noise_coordinates="isotropic pre-tanh latent Gaussian",
        noise_methods=["bc","residual"],disturbance_method="residual",
        conditions=conditions,paired_seeds=split["calibration"],
        source_sha256={p:digest(ROOT/"scripts"/p) for p in ("run_s13_e1.py","s13_runtime.py")},
        note="Pilot grid only. Freeze ranges after development results; no held-out selection."))
    noise,disturbances,costs=[],[],[]
    for task in ("S07","S08"):
        for method in ("bc","residual"):
            runtime=Runtime(task,method)
            write_json(a.output/f"{task}_{method}_identity.json",runtime.identity)
            costs.append(dict(task=task,method=method,stage="compile",control_steps=0,
                physics_substeps=0,wall_time_s=runtime.compile_sec))
            for std in (0.,.01,.03,.1):
                for seed in split["calibration"]:
                    row,trace,_=episode(runtime,seed,std)
                    row["checkpoint_id"]=runtime.identity["checkpoint_sha256"]
                    noise.append(row)
                    costs.append(dict(task=task,method=method,stage="noise_calibration",
                        control_steps=row["eval_control_steps"],physics_substeps=row["physics_substeps"],
                        wall_time_s=row["wall_time_s"]))
                    if std==0 and method=="residual":
                        disturbances.append(dict(row,disturbance_id="nominal"))
                    write_csv(a.output/"noise_calibration.csv",noise)
                    write_csv(a.output/"throughput.csv",costs)
                    write_csv(a.output/f"traces/{task}_{method}_std{std}_{seed}.csv",trace)
                subset=[r for r in noise if r["task"]==task and r["method"]==method and r["std"]==std]
                print(task,method,"std",std,"success",sum(r["episode_success"] for r in subset),"/",len(subset),flush=True)
        for name,kwargs in conditions[1:]:
            runtime=Runtime(task,"residual",**kwargs)
            write_json(a.output/f"{task}_{name}_identity.json",runtime.identity)
            costs.append(dict(task=task,method="residual",stage="compile",control_steps=0,
                physics_substeps=0,wall_time_s=runtime.compile_sec))
            for seed in split["calibration"]:
                row,trace,_=episode(runtime,seed)
                disturbances.append(dict(row,disturbance_id=name))
                costs.append(dict(task=task,method="residual",stage="disturbance_calibration",
                    control_steps=row["eval_control_steps"],physics_substeps=row["physics_substeps"],
                    wall_time_s=row["wall_time_s"]))
                write_csv(a.output/"disturbance_calibration.csv",disturbances)
                write_csv(a.output/"throughput.csv",costs)
                write_csv(a.output/f"traces/{task}_{name}_{seed}.csv",trace)
            subset=[r for r in disturbances if r["task"]==task and r["disturbance_id"]==name]
            print(task,name,"hold",sum(r["maintained"] for r in subset),"post",sum(r["post_event_success"] for r in subset),"drop",sum(r["dropped"] for r in subset),"/",len(subset),flush=True)
    write_json(a.output/"summary.json",dict(status="grid_complete_not_protocol_selected",
        noise_episodes=len(noise),disturbance_episodes=len(disturbances),
        control_steps=sum(r["control_steps"] for r in costs),
        physics_substeps=sum(r["physics_substeps"] for r in costs),
        online_control_steps=0,ppo_updates=0,auxiliary_updates=0))


if __name__=="__main__":main()
