"""Extend E1 one-factor calibration; explicitly account for extra development."""

import argparse
from pathlib import Path

import jax

from s13_runtime import OUT,Runtime,episode,write_json,write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",default=["S07","S08"])
    p.add_argument("--pushes",nargs="+",type=float,default=[1.2,2.4,4.8])
    p.add_argument("--frictions",nargs="*",type=float,default=[.9])
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-start",type=int,default=132000)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    jax.config.update("jax_default_matmul_precision","highest")
    jax.config.update("jax_pmap_shmap_merge",False)
    write_json(a.output/"grid.json",dict(tasks=a.tasks,pushes=a.pushes,frictions=a.frictions,
        seeds=list(range(a.seed_start,a.seed_start+a.seeds)),push_window=[10.,10.2],
        purpose="Development expansion, no changes to controller or rewards; final held-out not used."))
    rows=[];costs=[]
    conditions=[(f"push_{v:g}",dict(push=v)) for v in a.pushes]+[(f"friction_{v:g}",dict(friction=v)) for v in a.frictions]
    for task in a.tasks:
        for name,kwargs in conditions:
            rt=Runtime(task,**kwargs)
            costs.append(dict(task=task,stage="compile",control_steps=0,physics_substeps=0,wall_time_s=rt.compile_sec))
            write_json(a.output/f"{task}_{name}_identity.json",rt.identity)
            for seed in range(a.seed_start,a.seed_start+a.seeds):
                row,trace,_=episode(rt,seed)
                rows.append(dict(row,disturbance_id=name))
                write_csv(a.output/f"traces/{task}_{name}_{seed}.csv",trace)
                costs.append(dict(task=task,stage="disturbance_development_extension",
                    control_steps=row["eval_control_steps"],physics_substeps=row["physics_substeps"],wall_time_s=row["wall_time_s"]))
                write_csv(a.output/"disturbance_calibration.csv",rows);write_csv(a.output/"throughput.csv",costs)
            subset=[r for r in rows if r["task"]==task and r["disturbance_id"]==name]
            print(task,name,"hold",sum(r["maintained"] for r in subset),"post",sum(r["post_event_success"] for r in subset),
                "recover",sum(r["recovered"] for r in subset),"drop",sum(r["dropped"] for r in subset),"/",len(subset),flush=True)
    write_json(a.output/"summary.json",dict(status="complete",episodes=len(rows),
        control_steps=sum(r["control_steps"] for r in costs),physics_substeps=sum(r["physics_substeps"] for r in costs)))


if __name__=="__main__":main()
