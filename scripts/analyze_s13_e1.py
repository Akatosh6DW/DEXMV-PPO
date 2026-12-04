"""Summarize paired development calibration without selecting on held-out data."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from s13_runtime import OUT,write_json,write_csv


def wilson(k,n):
    z=1.96;p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h,c+h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=OUT/"E1")
    args=parser.parse_args();folder=args.input
    report=folder/"analysis";report.mkdir(exist_ok=True)
    noise=pd.read_csv(folder/"noise_calibration.csv")
    sources=[folder]+sorted(folder.parent.glob("E1_push_extension*"))
    sources=[s for s in sources if (s/"summary.json").exists()]
    disturbance=pd.concat([pd.read_csv(s/"disturbance_calibration.csv").assign(source=str(s)) for s in sources],ignore_index=True)
    nominal=(disturbance.friction==1)&(disturbance.mass==1)&(disturbance.push==0)
    # Raw runtime logs used this legacy name as an alias of the original task
    # criterion. Only the actual nominal condition is nominal success here.
    disturbance["nominal_success"]=disturbance.episode_success.where(nominal)
    disturbance.to_csv(report/"all_disturbance_episodes.csv",index=False)
    aggregates=[]
    for (task,method,std),df in noise.groupby(["task","method","std"],sort=False):
        k=int(df.episode_success.sum());n=len(df);low,high=wilson(k,n)
        aggregates.append(dict(task=task,method=method,std=std,n=n,successes=k,
            success_rate=k/n,wilson_low=low,wilson_high=high,
            target_rms_rad=float(np.sqrt(df.effective_target_noise_energy.mean())),
            saturation=df.target_saturation_rate.mean(),joint_motion=df.joint_motion_mean.mean(),
            dropped=int(df.dropped.sum()),best_hold_mean=df.best_hold_sec.mean()))
    write_csv(report/"noise_summary.csv",aggregates)
    table=pd.DataFrame(aggregates)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,task in zip(axes,("S07","S08")):
        for method in ("bc","residual"):
            df=table[(table.task==task)&(table.method==method)]
            ax.errorbar(df.target_rms_rad,df.success_rate,
                yerr=np.vstack((df.success_rate-df.wilson_low,df.wilson_high-df.success_rate)),
                marker="o",capsize=3,label=method)
        ax.set(title=f"{task} (4 paired development seeds)",xlabel="Effective target noise RMS (rad, 17-D norm)",ylim=(-.05,1.15))
        ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel("Original 30s task success (95% Wilson CI)")
    fig.tight_layout();fig.savefig(report/"exploration_scale.png",dpi=180);plt.close(fig)
    summary=[]
    for (task,condition),df in disturbance.groupby(["task","disturbance_id"],sort=False):
        summary.append(dict(task=task,condition=condition,n=len(df),
            original_success=int(df.episode_success.sum()),maintained=int(df.maintained.sum()),
            post_event_success=int(df.post_event_success.sum()),recovered_after_loss=int(df.recovered.sum()),
            pre_event_failed=int((~df.pre_event_valid).sum()),dropped=int(df.dropped.sum()),
            mean_best_hold_s=df.best_hold_sec.mean()))
    write_csv(report/"disturbance_summary.csv",summary)
    fig,axes=plt.subplots(2,1,figsize=(14,8),sharey=True)
    for ax,task in zip(axes,("S07","S08")):
        df=pd.DataFrame([r for r in summary if r["task"]==task]);x=np.arange(len(df))
        for offset,key,label in ((-.25,"original_success","Original success"),(0,"post_event_success","Post-event valid"),(.25,"dropped","Dropped")):
            ax.bar(x+offset,df[key]/df.n,width=.25,label=label)
        ax.set_xticks(x,[f"{r.condition} (n={r.n})" for r in df.itertuples()],rotation=35)
        ax.set(title=task,ylim=(0,1.05));ax.legend(fontsize=8)
        ax.set_ylabel("Fraction of all reset episodes")
    fig.tight_layout();fig.savefig(report/"disturbance_calibration.png",dpi=180);plt.close(fig)
    chosen=[]
    for task in ("S07","S08"):
        pushes=disturbance[(disturbance.task==task)&(disturbance.push>0)]
        for want in (True,False):
            df=pushes[pushes.recovered] if want else pushes[~pushes.post_event_success]
            if want and not len(df):df=pushes[pushes.post_event_success]
            if len(df):chosen.append(df.iloc[0])
    fig,axes=plt.subplots(max(len(chosen),1),4,figsize=(13,3*max(len(chosen),1)),squeeze=False)
    for row,axs in zip(chosen,axes):
        trace=pd.read_csv(Path(row.source)/f"traces/{row.task}_{row.disturbance_id}_{row.eval_seed}.csv")
        for ax,key in zip(axs,("height_loss","speed","valid","residual_norm")):
            ax.plot(trace.time,trace[key]);ax.axvspan(10,10.2,color="red",alpha=.15)
            ax.set(title=f"{row.task} {row.disturbance_id} seed={row.eval_seed}\n{key}",xlabel="Time (s)",xlim=(8,16))
            ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(report/"event_timeseries.png",dpi=160);plt.close(fig)
    costs=pd.concat([pd.read_csv(s/"throughput.csv") for s in sources],ignore_index=True)
    totals=costs.groupby("stage")[["control_steps","physics_substeps","wall_time_s"]].sum().reset_index()
    totals.to_csv(report/"cost_summary.csv",index=False)
    write_json(report/"analysis.json",dict(status="development_summary_only",noise_cases=len(noise),
        disturbance_cases=len(disturbance),test_seeds_used=False,
        note="Per-condition n is a pilot, not a performance claim; static-friction post-event metric has no friction transition.",
        online_steps=0,ppo_updates=0))
    print(table.to_string(index=False));print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__":main()
