"""Direction-ranking diagnostics with grouped fitting and independent validation.

This ridge diagnostic is not the proposed PPO covariance network. A failed fit
is evidence about this pilot/estimator, not proof that all direction learning is
impossible. All scores are centered within anchor to remove state difficulty.
"""

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from s13_runtime import OUT,write_json,write_csv


def center(y,ids):
    y=np.asarray(y).copy()
    for key in np.unique(ids):
        mask=ids==key;y[mask]-=y[mask].mean(axis=0)
    return y


def corr(x,y):
    return None if len(x)<3 or np.std(x)<1e-12 or np.std(y)<1e-12 else float(spearmanr(x,y).statistic)


def features(rows,manifest,train_ids,kind):
    train_obs=np.stack([manifest[k]["actor_observation"] for k in train_ids])
    mean=train_obs.mean(0);scale=np.maximum(train_obs.std(0),1e-3)
    _,_,vt=np.linalg.svd((train_obs-mean)/scale,full_matrices=False)
    ans=[]
    for row in rows.itertuples():
        anchor=manifest[row.anchor_id]
        u=np.asarray(anchor["directions"])[row.direction_id]
        direction=u*u if kind=="diagonal" else np.outer(u,u)[np.triu_indices(17)]
        pcs=((np.asarray(anchor["actor_observation"])-mean)/scale)@vt[:2].T
        # PCA magnitude normalization is fitted on training states only.
        pc_scale=np.maximum(np.std(((train_obs-mean)/scale)@vt[:2].T,axis=0),1.)
        state=np.r_[1.,pcs/pc_scale]
        ans.append(np.outer(state,direction).ravel())
    return center(np.stack(ans),rows.anchor_id.to_numpy())


def fit_predict(rows,manifest,train_ids,test_ids,kind,alpha):
    x=features(rows,manifest,train_ids,kind)
    y=center(rows.S.to_numpy(float),rows.anchor_id.to_numpy())
    train=rows.anchor_id.isin(train_ids).to_numpy();test=rows.anchor_id.isin(test_ids).to_numpy()
    # Dual ridge keeps computation bounded for the full symmetric quadratic.
    xt=x[train];a=np.linalg.solve(xt@xt.T+alpha*np.eye(len(xt)),y[train])
    return x[test]@xt.T@a,y[test]


def bootstrap_gain(y,pred,groups):
    rng=np.random.default_rng(136900);unique=np.unique(groups);samples=[]
    for _ in range(1000):
        ids=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        samples.append(float(np.mean(y[ids]**2-(y[ids]-pred[ids])**2)))
    return np.quantile(samples,[.025,.975]).tolist()


def main():
    started=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,default=OUT/"E2")
    p.add_argument("--extra",type=Path)
    a=p.parse_args();report=a.input/"analysis";report.mkdir(exist_ok=True)
    sources=[a.input]+([a.extra] if a.extra else [])
    entries=[]
    for source in sources:
        data=json.loads((source/"anchors_manifest.json").read_text())
        if not data["complete"]:raise RuntimeError(f"Incomplete anchor acquisition {source}")
        if not (source/"summary.json").exists():raise RuntimeError(f"Incomplete probes {source}")
        entries.extend(data["anchors"])
    manifest={r["anchor_id"]:r for r in entries}
    assert len(manifest)==len(entries),"Duplicate anchor IDs"
    labels=pd.concat([pd.read_csv(s/"direction_labels.csv") for s in sources],ignore_index=True)
    probes=pd.concat([pd.read_csv(s/"probe_rollouts.csv") for s in sources],ignore_index=True)
    repeat=pd.read_csv(a.input/"repeat_labels.csv")
    long=pd.concat([pd.read_csv(s/"long_outcomes.csv") for s in sources],ignore_index=True)
    horizon=[];predictions=[];models=[];gates=[]
    for task in ("S07","S08"):
        df=labels[(labels.task==task)&(labels.H==40)].reset_index(drop=True)
        train_ids=[k for k,v in manifest.items() if v["task"]==task and v["split"]=="primary"]
        test_ids=[k for k,v in manifest.items() if v["task"]==task and v["split"]=="independent"]
        seed_groups=sorted(set(manifest[k]["eval_seed"] for k in train_ids))
        candidates=[]
        for kind in ("diagonal","quadratic"):
            for alpha in (.01,.1,1.,10.):
                squared=[]
                for fold in range(4):
                    held=[k for k in train_ids if seed_groups.index(manifest[k]["eval_seed"])%4==fold]
                    fit=[k for k in train_ids if k not in held]
                    if not held or not fit:continue
                    prediction,y=fit_predict(df,manifest,fit,held,kind,alpha)
                    squared.extend((prediction-y)**2)
                candidates.append(dict(task=task,kind=kind,alpha=alpha,cv_mse=float(np.mean(squared))))
        winner=min(candidates,key=lambda r:r["cv_mse"])
        models.extend(candidates)
        pred,y=fit_predict(df,manifest,train_ids,test_ids,winner["kind"],winner["alpha"])
        test=df[df.anchor_id.isin(test_ids)]
        groups=np.asarray([manifest[k]["eval_seed"] for k in test.anchor_id])
        ci=bootstrap_gain(y,pred,groups)
        for row,yy,pp in zip(test.itertuples(),y,pred):
            predictions.append(dict(task=task,anchor_id=row.anchor_id,direction_id=row.direction_id,
                centered_S=float(yy),predicted_centered_S=float(pp),independent=True))
        pivot=labels[(labels.task==task)&(labels.split=="primary")].pivot(index=["anchor_id","direction_id"],columns="H",values="S")
        ids=np.asarray(pivot.index.get_level_values(0));hcor={}
        for h1,h2 in ((8,20),(8,40),(20,40)):
            value=corr(center(pivot[h1].to_numpy(),ids),center(pivot[h2].to_numpy(),ids))
            hcor[f"{h1}_{h2}"]=value
            horizon.append(dict(task=task,comparison=f"H{h1}_H{h2}",n_directions=len(pivot),spearman=value))
        ll=df[df.S_long.notna()&(df.split==("independent" if a.extra else "primary"))]
        long_corr=corr(center(ll.S.to_numpy(),ll.anchor_id.to_numpy()),center(ll.S_tail.to_numpy(),ll.anchor_id.to_numpy()))
        horizon.append(dict(task=task,comparison="H40_disjoint_tail",n_directions=len(ll),spearman=long_corr))
        horizon.append(dict(task=task,comparison="H40_long_including_shared_prefix",n_directions=len(ll),
            spearman=corr(center(ll.S.to_numpy(),ll.anchor_id.to_numpy()),center(ll.S_long.to_numpy(),ll.anchor_id.to_numpy()))))
        rep=repeat[repeat.task==task].merge(df,on=["anchor_id","direction_id","task"],suffixes=("_repeat","_original"))
        repeat_corr=corr(center(rep.S_original.to_numpy(),rep.anchor_id.to_numpy()),center(rep.S_repeat.to_numpy(),rep.anchor_id.to_numpy()))
        repeat_mae=float(np.mean(np.abs(rep.S_original-rep.S_repeat)))
        physical=probes[(probes.task==task)&(probes.H==40)&(probes.sign!=0)]
        measurable=float((physical.first_hand_difference_from_baseline>1e-6).mean())
        spread=df[df.split=="primary"].groupby("anchor_id").S.agg(lambda x:x.max()-x.min())
        independent_corr=corr(y,pred)
        gates.append(dict(task=task,primary_anchors=len(train_ids),independent_anchors=len(test_ids),
            independent_unique_initial_seeds=len(np.unique(groups)),
            measurable_fraction=measurable,median_direction_score_range=float(spread.median()),
            physical_amplitude_asymmetry_fraction=float(df.asymmetry_flag.mean()),
            mixed_benefit_harm_fraction=float(df.mixed_benefit_harm.mean()),
            repeat_spearman=repeat_corr,repeat_mae=repeat_mae,
            horizon_spearman=hcor,disjoint_tail_spearman=long_corr,
            long_validation_split="independent" if a.extra else "primary_only_preliminary",
            independent_spearman=independent_corr,independent_mse=float(np.mean((pred-y)**2)),
            isotropic_direction_baseline_mse=float(np.mean(y*y)),mse_gain_cluster_ci95=ci,
            selected_diagnostic=winner,
            decision="supported_for_E3_pilot" if (a.extra and len(np.unique(groups))>=6 and measurable>=.95 and repeat_corr is not None and repeat_corr>.5 and
                long_corr is not None and long_corr>.3 and ci[0]>0) else "not_yet_supported",
            limit="This pilot diagnostic does not establish impossibility; correlated anchors are grouped by acquisition seed."))
    write_csv(a.input/"horizon_validation.csv",horizon)
    write_csv(report/"independent_predictions.csv",predictions)
    write_csv(report/"grouped_cv.csv",models)
    write_json(report/"gate_decision.json",dict(tasks=gates,
        criterion="measurable >=95%, repeat rank >0.5, independent H40-disjoint-tail rank >0.3, >=6 independent initial seed groups, positive seed-cluster 95% CI for independent directional MSE gain",
        next="E3 only if its task's gate is supported; otherwise document uncertainty and diagnose before expansion"))
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for i,task in enumerate(("S07","S08")):
        df=labels[(labels.task==task)&(labels.H==40)&labels.S_long.notna()&
            (labels.split==("independent" if a.extra else "primary"))]
        for category,part in df.groupby("category"):
            axes[i,0].scatter(part.S,part.S_tail,s=20,alpha=.6,label=category)
        axes[i,0].legend(fontsize=8)
        axes[i,0].set(title=f"{task}: short vs disjoint tail",xlabel="S during first 2s",ylabel="S after first 2s to recovery endpoint")
        df=pd.DataFrame([r for r in predictions if r["task"]==task])
        axes[i,1].scatter(df.predicted_centered_S,df.centered_S,s=20,alpha=.6)
        limit=max(float(df.predicted_centered_S.abs().max()),float(df.centered_S.abs().max()),1e-6)*1.1
        axes[i,1].plot([-limit,limit],[-limit,limit],color="gray",linestyle="--",linewidth=1)
        axes[i,1].set(xlim=(-limit,limit),ylim=(-limit,limit))
        axes[i,1].set(title=f"{task}: independent states + directions",xlabel="Predicted within-anchor S deviation",ylabel="Observed within-anchor S deviation")
    for ax in axes.ravel():
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="both",style="sci",scilimits=(-3,3))
    fig.tight_layout();fig.savefig(report/"direction_validation.png",dpi=180);plt.close(fig)
    recovery=long.groupby(["task","category","anchor_failed"]).agg(branches=("sign","size"),
        success=("post_event_success","sum"),dropped=("dropped","sum"),censored=("censored","sum")).reset_index()
    recovery.to_csv(report/"common_snapshot_branch_outcomes.csv",index=False)
    pd.concat([pd.read_csv(s/"throughput.csv") for s in sources]).groupby("stage")[["control_steps","physics_substeps","wall_time_s"]].sum().to_csv(report/"cost_summary.csv")
    write_json(report/"analysis_cost.json",dict(wall_time_s=time.perf_counter()-started,
        diagnostic_ridge_fits=66,gradient_updates=0,ppo_updates=0,simulation_steps=0,
        scope="grouped cross-validation, final fits, bootstrap, tables and figures; no PPO training"))
    print(json.dumps(gates,indent=2))


if __name__=="__main__":main()
