"""Additional disjoint-seed, new-direction validation, including long tails."""

import argparse
import json
from pathlib import Path
import pickle
import time

import jax
import numpy as np
import yaml

from s13_runtime import OUT,ROOT,Runtime,write_json,write_csv,digest
from run_s13_e2 import orthogonal_directions,qualifies,branch,prefix,outcome


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT/"E2_validation")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    jax.config.update("jax_default_matmul_precision","highest")
    jax.config.update("jax_pmap_shmap_merge",False)
    protocol=yaml.safe_load((OUT/"E1/disturbance_protocol.yaml").read_text())
    write_json(a.output/"preregistered_protocol.json",dict(
        purpose="Disjoint seeds across categories, new directions, and independent disjoint long tail validation",
        anchors_per_category=4,seed_ranges=dict(normal=[134100,134130],slip=[134130,134160],post_push=[134160,134190]),
        long_extension="first two accepted anchors in each category; never selected on probe outcome",
        unchanged_protocol_sha256=digest(OUT/"E1/disturbance_protocol.yaml"),
        source_sha256={f:digest(ROOT/"scripts"/f) for f in ("run_s13_e2_validation.py","run_s13_e2.py","s13_runtime.py")}))
    anchors=[];costs=[];rollouts=[];labels=[];long=[]
    for task in ("S07","S08"):
        cache={}
        for category,start in (("normal",134100),("slip",134130),("post_push",134160)):
            condition=protocol["tasks"][task]["anchor_conditions"][category]
            key=json.dumps(condition,sort_keys=True)
            if key not in cache:
                cache[key]=Runtime(task,**condition)
                costs.append(dict(task=task,stage="compile",control_steps=0,physics_substeps=0,wall_time_s=cache[key].compile_sec))
            rt=cache[key];accepted=0
            for seed in range(start,start+30):
                state=rt.reset(seed);before=rt.count;started=time.perf_counter();found=False
                for _ in range(280 if category=="slip" else 180 if category=="normal" else 204):
                    state=rt.step(state,rt.action(state));row=rt.row(state)
                    vz=float(rt.env._cube_vel(state.data)[2])
                    if qualifies(category,row,vz):found=True;break
                    if bool(state.done):break
                costs.append(dict(task=task,stage="independent_anchor_acquisition",eval_seed=seed,
                    control_steps=rt.count-before,physics_substeps=(rt.count-before)*10,
                    wall_time_s=time.perf_counter()-started,accepted=found))
                if not found:continue
                aid=f"{task}_independent_extra_{category}_{accepted:02d}"
                snapshot=rt.snapshot(state,np.random.default_rng(seed+1900000))
                path=a.output/"snapshots"/(aid+".pkl");path.parent.mkdir(exist_ok=True);path.write_bytes(pickle.dumps(snapshot))
                directions=orthogonal_directions(seed+4000000)
                anchor_step=int(state.info["step"]);amplitude=protocol["tasks"][task]["probe_latent_norm"]
                entry=dict(anchor_id=aid,task=task,split="independent",category=category,eval_seed=seed,
                    anchor_step=anchor_step,condition=condition,observation=row,vz=vz,
                    snapshot=str(path.relative_to(a.output)),snapshot_sha256=digest(path),identity=rt.identity,
                    directions=directions.tolist(),direction_seed=seed+4000000,
                    actor_observation=np.asarray(state.obs["state"]).tolist(),latent_amplitude=amplitude)
                anchors.append(entry);extend=accepted<2;results={};tails={};totals={}
                for d,sign in [(-1,0)]+[(d,s) for d in range(4) for s in (1,-1)]:
                    result=branch(rt,snapshot,np.zeros(17) if d<0 else directions[d],sign,amplitude,40)
                    results[d,sign]=result
                    costs.append(dict(task=task,stage="independent_probe_extra",anchor_id=aid,direction_id=d,sign=sign,
                        control_steps=result["actual_steps"],physics_substeps=result["actual_steps"]*10,wall_time_s=result["wall_time_s"]))
                    write_csv(a.output/f"traces/{aid}_d{d}_s{sign}.csv",result["trace"])
                    for h in (8,20,40):
                        rollouts.append(dict(anchor_id=aid,task=task,split="independent",category=category,
                            direction_id=d,sign=sign,**prefix(result,h),
                            probe_amplitude_actual=result["probe_amplitude_actual"],
                            target_saturation_rate=result["target_saturation_rate"],
                            first_hand_difference_from_baseline=float(np.linalg.norm(result["first_hand"]-results[-1,0]["first_hand"]))))
                    if extend:
                        state=result["state"];trace=list(result["trace"]);endpoint=max(anchor_step+100,304)
                        before=rt.count;started=time.perf_counter()
                        while not bool(state.done) and int(state.info["step"])<endpoint:
                            state=rt.step(state,rt.action(state));trace.append(rt.row(state))
                        costs.append(dict(task=task,stage="independent_long_extension",anchor_id=aid,direction_id=d,sign=sign,
                            control_steps=rt.count-before,physics_substeps=(rt.count-before)*10,wall_time_s=time.perf_counter()-started))
                        write_csv(a.output/f"long_traces/{aid}_d{d}_s{sign}.csv",trace)
                        tails[d,sign]=sum(r["reward"] for r in trace[40:]);totals[d,sign]=sum(r["reward"] for r in trace)
                        long.append(dict(anchor_id=aid,task=task,category=category,direction_id=d,sign=sign,
                            anchor_failed=not entry["observation"]["valid"],anchor_alive=True,
                            J_long=totals[d,sign],J_tail=tails[d,sign],H_long=endpoint-anchor_step,
                            tail_valid_steps=sum(r["valid"] for r in trace[40:]),**outcome(trace,anchor_step)))
                for d in range(4):
                    pn,mn=[results[d,s]["probe_amplitude_actual"] for s in (1,-1)]
                    for h in (8,20,40):
                        j0,jp_,jm=[prefix(results[k],h)["J"] for k in ((-1,0),(d,1),(d,-1))]
                        labels.append(dict(anchor_id=aid,task=task,split="independent",category=category,direction_id=d,H=h,
                            J0=j0,Jplus=jp_,Jminus=jm,signed_loss=j0-(jp_+jm)/2,S=max(0.,j0-(jp_+jm)/2),
                            actual_norm_plus=pn,actual_norm_minus=mn,amplitude_asymmetry=abs(pn-mn)/max(pn,mn,1e-12),
                            asymmetry_flag=abs(pn-mn)/max(pn,mn,1e-12)>.1,mixed_benefit_harm=(jp_-j0)*(jm-j0)<0,
                            S_long=max(0.,totals[-1,0]-(totals[d,1]+totals[d,-1])/2) if extend else None,
                            S_tail=max(0.,tails[-1,0]-(tails[d,1]+tails[d,-1])/2) if extend else None))
                accepted+=1
                write_json(a.output/"anchors_manifest.json",dict(anchors=anchors,complete=False))
                for name,records in (("throughput",costs),("probe_rollouts",rollouts),("direction_labels",labels),("long_outcomes",long)):
                    write_csv(a.output/(name+".csv"),records)
                print("validated",aid,"seed",seed,flush=True)
                if accepted==4:break
            if accepted<4:raise RuntimeError(f"Insufficient {task} {category} independent anchors: {accepted}/4")
    write_json(a.output/"anchors_manifest.json",dict(anchors=anchors,complete=True))
    write_json(a.output/"summary.json",dict(status="complete",independent_anchors=len(anchors),
        control_steps=sum(x["control_steps"] for x in costs),physics_substeps=sum(x["physics_substeps"] for x in costs)))


if __name__=="__main__":main()
