"""Paired first-step branch probes with independent states/directions and costs.

Every branch restores the complete state. Branch data are diagnostic and are
never inserted into PPO rollouts. Coordinates are pre-tanh policy latents.
"""

import argparse
import copy
import json
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jp
import numpy as np
import yaml

from s13_runtime import OUT, ROOT, Runtime, digest, write_csv, write_json


def orthogonal_directions(seed):
    q,r=np.linalg.qr(np.random.default_rng(seed).normal(size=(17,4)))
    q=q*np.where(np.diag(r)<0,-1.,1.)[None,:]
    np.testing.assert_allclose(q.T@q,np.eye(4),atol=1e-12)
    return q.T


def qualifies(category,row,vz):
    if row["dropped"]:return False
    if category=="normal":return row["step"]==180 and row["valid"]
    if category=="post_push":return row["step"]==204
    return (60<=row["step"]<=280 and .001<row["height_loss"]<.045 and
            (vz<-.002 or (not row["valid"] and row["speed"]>.005)))


def branch(runtime,snapshot,direction,sign,amplitude,steps):
    state,rng=runtime.restore(snapshot)
    initial_ctrl=np.asarray(state.data.ctrl)
    initial_hand=np.asarray(state.data.qpos)[np.asarray(runtime.env._hand_qids)]
    mean=runtime.mean_fn(state.obs)
    deterministic=jp.tanh(mean)
    action=jp.tanh(mean+jp.asarray(sign*amplitude*direction,dtype=jp.float32))
    delta=np.asarray(runtime.target_fn(state,action)-runtime.target_fn(state,deterministic))
    target=np.asarray(runtime.target_fn(state,action))
    first_saturation=float(np.mean((np.abs(target-initial_ctrl)>=.1-1e-6)|
        (target<=np.asarray(runtime.env._lowers)+1e-6)|(target>=np.asarray(runtime.env._uppers)-1e-6)))
    trace=[];started=time.perf_counter();before=runtime.count
    first_state=None
    for k in range(steps):
        state=runtime.step(state,action if k==0 else runtime.action(state))
        if k==0:first_state=np.asarray(state.data.qpos)[np.asarray(runtime.env._hand_qids)].copy()
        row=runtime.row(state)
        row.update(k=k+1,vz=float(runtime.env._cube_vel(state.data)[2]),
                   residual_norm=float(np.linalg.norm(np.asarray(state.data.ctrl)-np.asarray(runtime.env.next_base(state.info["step"]-1)))),
                   applied_push=float(np.linalg.norm(np.asarray(state.info["applied_push"]))))
        trace.append(row)
        if bool(state.done):break
    return dict(trace=trace,state=state,actual_steps=runtime.count-before,
        wall_time_s=time.perf_counter()-started,probe_amplitude_actual=float(np.linalg.norm(delta)),
        target_delta=delta.tolist(),target_saturation_rate=first_saturation,
        first_hand_motion=float(np.linalg.norm(first_state-initial_hand)),first_hand=first_state)


def prefix(result,h):
    trace=result["trace"][:h]
    return dict(H=h,J=sum(r["reward"] for r in trace),
        actual_steps=len(trace),absorbing_after_drop=len(trace)<h,
        height_loss=trace[-1]["height_loss"],speed=trace[-1]["speed"],
        valid_fraction=sum(r["valid"] for r in trace)/h,
        dropped=trace[-1]["dropped"],final_valid=trace[-1]["valid"],
        max_penetration=max(r["penetration"] for r in trace),
        forbidden_steps=sum(r["forbidden"] for r in trace))


def outcome(trace,anchor_step):
    # Evaluate a full 2s interval beginning <=3s after the anchor/event end.
    origin=max(anchor_step,204)
    eligible=[r for r in trace if r["step"]>origin]
    recovery=None
    for i,r in enumerate(eligible):
        if r["step"]-1-origin>60:break
        if len(eligible[i:i+40])==40 and all(x["valid"] for x in eligible[i:i+40]):
            recovery=(r["step"]-1-origin)*.05
            break
    return dict(post_event_success=recovery is not None,recovery_time_s=recovery,
        censored=recovery is None,dropped=trace[-1]["dropped"],
        final_valid=trace[-1]["valid"],final_height_loss=trace[-1]["height_loss"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=OUT/"E1/disturbance_protocol.yaml")
    parser.add_argument("--output",type=Path,default=OUT/"E2")
    args=parser.parse_args()
    protocol=yaml.safe_load(args.protocol.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    jax.config.update("jax_default_matmul_precision","highest")
    jax.config.update("jax_pmap_shmap_merge",False)
    write_json(args.output/"preregistered_protocol.json",dict(
        protocol_sha256=digest(args.protocol),protocol=protocol,
        primary_quotas=dict(normal=8,slip=12,post_push=12),
        validation_quotas=dict(normal=2,slip=3,post_push=3),
        probe_coordinate="pre-tanh latent",probe_duration_steps=1,
        horizons=[8,20,40],directions_per_anchor=4,
        continuation="same frozen deterministic feedback policy on each branch's own observations",
        termination="No simulation after done. Absorbing zero reward for remaining prefix steps; terminal penalty retained.",
        extension="first two anchors per task/category in primary; continue same branch to max(anchor+100,304), >=5s post anchor and event",
        repeat="first anchor per task/category; independent tactile RNG shared within its nine branches",
        gate="measurable >=95%, repeat rank >0.5, H40-disjoint-tail rank >0.3, positive seed-cluster 95% CI for independent directional MSE gain",
        source_sha256={p:digest(ROOT/"scripts"/p) for p in ("run_s13_e2.py","s13_runtime.py")},
        selection="earliest qualifying state, ascending seed; never selected on branch outcomes"))
    anchors=[];costs=[];rollouts=[];labels=[];extensions=[];repeats=[]
    runtimes={}
    seen=set()
    for split,quotas,start in (("primary",dict(normal=8,slip=12,post_push=12),133000),
                               ("independent",dict(normal=2,slip=3,post_push=3),134000)):
        for task in ("S07","S08"):
            for category,quota in quotas.items():
                condition=protocol["tasks"][task]["anchor_conditions"][category]
                key=(task,json.dumps(condition,sort_keys=True))
                if key not in runtimes:
                    rt=Runtime(task,**condition);runtimes[key]=rt
                    costs.append(dict(task=task,split=split,stage="compile",control_steps=0,
                                      physics_substeps=0,wall_time_s=rt.compile_sec))
                rt=runtimes[key];accepted=0
                for seed in range(start,start+256):
                    state=rt.reset(seed);rng=np.random.default_rng(seed+1900000)
                    started=time.perf_counter();before=rt.count
                    picked=None
                    for step in range(280 if category=="slip" else 180 if category=="normal" else 204):
                        state=rt.step(state,rt.action(state))
                        row=rt.row(state);vz=float(rt.env._cube_vel(state.data)[2])
                        uid=(task,seed,int(state.info["step"]),key[1])
                        if qualifies(category,row,vz) and uid not in seen:
                            picked=(row,vz,uid);break
                        if bool(state.done):break
                    costs.append(dict(task=task,split=split,stage="anchor_acquisition",category=category,
                        eval_seed=seed,control_steps=rt.count-before,physics_substeps=(rt.count-before)*10,
                        wall_time_s=time.perf_counter()-started,accepted=picked is not None))
                    if picked is None:continue
                    row,vz,uid=picked;seen.add(uid)
                    aid=f"{task}_{split}_{category}_{accepted:02d}"
                    snap=rt.snapshot(state,rng)
                    path=args.output/"snapshots"/(aid+".pkl");path.parent.mkdir(exist_ok=True)
                    path.write_bytes(pickle.dumps(snap))
                    direction_seed=seed+accepted*10000+(11 if category=="normal" else 22 if category=="slip" else 33)
                    directions=orthogonal_directions(direction_seed)
                    entry=dict(anchor_id=aid,task=task,split=split,category=category,eval_seed=seed,
                        anchor_step=int(state.info["step"]),condition=condition,observation=row,vz=vz,
                        snapshot=str(path.relative_to(args.output)),snapshot_sha256=digest(path),
                        direction_seed=direction_seed,directions=directions.tolist(),identity=rt.identity,
                        actor_observation=np.asarray(state.obs["state"]).tolist(),
                        latent_amplitude=protocol["tasks"][task]["probe_latent_norm"])
                    anchors.append(entry);accepted+=1
                    write_json(args.output/"anchors_manifest.json",dict(anchors=anchors,complete=False))
                    write_csv(args.output/"throughput.csv",costs)
                    if accepted>=quota:break
                if accepted<quota:
                    raise RuntimeError(f"Only {accepted}/{quota} {task} {category} anchors; preserve incomplete run and recalibrate.")
                print("acquired",task,split,category,accepted,flush=True)
    assert sum(x["split"]=="primary" for x in anchors)==64
    write_json(args.output/"anchors_manifest.json",dict(anchors=anchors,complete=True,
        primary_count=64,independent_count=16,scope="development only; final test seeds untouched"))
    for entry in anchors:
        aid=entry["anchor_id"];task=entry["task"];split=entry["split"]
        rt=runtimes[(task,json.dumps(entry["condition"],sort_keys=True))]
        snap=pickle.loads((args.output/entry["snapshot"]).read_bytes())
        directions=np.asarray(entry["directions"]);amplitude=entry["latent_amplitude"]
        index=int(aid.rsplit("_",1)[1])
        extend=split=="primary" and index<2
        do_repeat=split=="primary" and index==0
        results={};long_returns={}
        pairs=[(-1,0)]+[(d,s) for d in range(4) for s in (1,-1)]
        for d,sign in pairs:
            direction=np.zeros(17) if d<0 else directions[d]
            result=branch(rt,snap,direction,sign,amplitude,40)
            results[d,sign]=result
            costs.append(dict(task=task,split=split,stage="primary_probe" if split=="primary" else "independent_probe",
                anchor_id=aid,direction_id=d,sign=sign,control_steps=result["actual_steps"],
                physics_substeps=result["actual_steps"]*10,wall_time_s=result["wall_time_s"]))
            write_csv(args.output/f"traces/{aid}_d{d}_s{sign}.csv",result["trace"])
            for h in (8,20,40):
                rollouts.append(dict(anchor_id=aid,task=task,split=split,category=entry["category"],
                    direction_id=d,sign=sign,**prefix(result,h),
                    probe_amplitude_actual=result["probe_amplitude_actual"],
                    target_saturation_rate=result["target_saturation_rate"],
                    first_hand_motion=result["first_hand_motion"],
                    first_hand_difference_from_baseline=float(np.linalg.norm(result["first_hand"]-results[-1,0]["first_hand"])),
                    continuation_policy_id=rt.identity["checkpoint_sha256"],
                    rng_config=f"complete snapshot {entry['snapshot_sha256']}, shared exogenous stream"))
            if extend:
                state=result["state"];trace=list(result["trace"])
                endpoint=max(entry["anchor_step"]+100,304)
                started=time.perf_counter();before=rt.count
                while not bool(state.done) and int(state.info["step"])<endpoint:
                    state=rt.step(state,rt.action(state))
                    row=rt.row(state);row.update(k=len(trace)+1,
                        residual_norm=float(np.linalg.norm(np.asarray(state.data.ctrl)-np.asarray(rt.env.next_base(state.info["step"]-1)))))
                    trace.append(row)
                costs.append(dict(task=task,split=split,stage="long_extension",anchor_id=aid,
                    direction_id=d,sign=sign,control_steps=rt.count-before,
                    physics_substeps=(rt.count-before)*10,wall_time_s=time.perf_counter()-started))
                write_csv(args.output/f"long_traces/{aid}_d{d}_s{sign}.csv",trace)
                total=sum(r["reward"] for r in trace);long_returns[d,sign]=total
                extensions.append(dict(anchor_id=aid,task=task,category=entry["category"],direction_id=d,sign=sign,
                    anchor_failed=not entry["observation"]["valid"],anchor_alive=True,
                    J_long=total,J_tail=sum(r["reward"] for r in trace[40:]),
                    tail_valid_steps=sum(r["valid"] for r in trace[40:]),
                    H_long=endpoint-entry["anchor_step"],**outcome(trace,entry["anchor_step"])))
        for d in range(4):
            for h in (8,20,40):
                base,plus,minus=[prefix(results[k],h) for k in ((-1,0),(d,1),(d,-1))]
                plusnorm,minusnorm=[results[d,s]["probe_amplitude_actual"] for s in (1,-1)]
                labels.append(dict(anchor_id=aid,task=task,split=split,category=entry["category"],
                    direction_id=d,H=h,J0=base["J"],Jplus=plus["J"],Jminus=minus["J"],
                    signed_loss=base["J"]-(plus["J"]+minus["J"])/2,
                    S=max(0.,base["J"]-(plus["J"]+minus["J"])/2),
                    actual_norm_plus=plusnorm,actual_norm_minus=minusnorm,
                    amplitude_asymmetry=abs(plusnorm-minusnorm)/max(plusnorm,minusnorm,1e-12),
                    asymmetry_flag=abs(plusnorm-minusnorm)/max(plusnorm,minusnorm,1e-12)>.1,
                    mixed_benefit_harm=(plus["J"]-base["J"])*(minus["J"]-base["J"])<0,
                    S_long=max(0.,long_returns[-1,0]-(long_returns[d,1]+long_returns[d,-1])/2) if extend else None,
                    S_tail=max(0.,(long_returns[-1,0]-prefix(results[-1,0],40)["J"])-
                        ((long_returns[d,1]-prefix(results[d,1],40)["J"])+
                         (long_returns[d,-1]-prefix(results[d,-1],40)["J"]))/2) if extend else None))
        if do_repeat:
            repeat_snap=copy.deepcopy(snap)
            repeat_snap["state"].info["touch_rng"]=np.asarray(jax.random.PRNGKey(entry["eval_seed"]+2300000))
            rr={}
            for d,sign in pairs:
                rr[d,sign]=branch(rt,repeat_snap,np.zeros(17) if d<0 else directions[d],sign,amplitude,40)
                result=rr[d,sign]
                costs.append(dict(task=task,split=split,stage="independent_rng_repeat",anchor_id=aid,
                    direction_id=d,sign=sign,control_steps=result["actual_steps"],
                    physics_substeps=result["actual_steps"]*10,wall_time_s=result["wall_time_s"]))
            for d in range(4):
                j0,jp_,jm=[prefix(rr[k],40)["J"] for k in ((-1,0),(d,1),(d,-1))]
                repeats.append(dict(anchor_id=aid,task=task,direction_id=d,
                    J0=j0,Jplus=jp_,Jminus=jm,S=max(0.,j0-(jp_+jm)/2),
                    rng_seed=entry["eval_seed"]+2300000,
                    tactile_noise=float(rt.env.tactile_noise),
                    tactile_actor_enabled=bool(rt.env.tactile_enabled)))
        write_csv(args.output/"probe_rollouts.csv",rollouts)
        write_csv(args.output/"direction_labels.csv",labels)
        write_csv(args.output/"throughput.csv",costs)
        if extensions:write_csv(args.output/"long_outcomes.csv",extensions)
        if repeats:write_csv(args.output/"repeat_labels.csv",repeats)
        print("probed",aid,flush=True)
    write_json(args.output/"summary.json",dict(status="probes_complete_analysis_pending",anchors=len(anchors),
        primary_anchors=64,independent_anchors=16,
        control_steps=sum(r["control_steps"] for r in costs),physics_substeps=sum(r["physics_substeps"] for r in costs),
        online_control_steps=0,ppo_updates=0,auxiliary_updates=0))


if __name__=="__main__":main()
