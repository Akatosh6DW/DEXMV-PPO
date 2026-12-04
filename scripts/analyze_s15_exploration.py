"""Plot fixed-weight paired exploration probes, not new independent trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from s13_runtime import digest, write_csv, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--probes",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    records=[]
    configs=[]
    sources={}
    for probe in args.probes:
        cfg=json.loads((probe/"config.json").read_text())
        summary=json.loads((probe/"summary.json").read_text())
        if summary["status"] != "completed" or cfg["training_updates"] or cfg["mean_weights_changed"]:
            raise ValueError("Require completed, fixed-mean probes")
        configs.append(cfg)
        for row in csv.DictReader((probe/"metrics.csv").open()):
            file=probe/f"{row['mode']}_episodes.json"
            episodes=json.loads(file.read_text())
            if [e["seed"] for e in episodes] != cfg["seeds"]:
                raise ValueError("Changed case identity")
            success=np.asarray([e["success30"] for e in episodes])
            if success.dtype != bool or not np.isclose(success.mean(),float(row["success30"])):
                raise ValueError("Success rate disagrees with episodes")
            records.append(dict(probe=probe.name,mode=row["mode"],count=len(episodes),
                successes=int(success.sum()),success30=float(row["success30"]),
                pad_hold_sec=float(row["pad_hold_sec"]),
                wrong_side_fraction=float(row["wrong_side_fraction"]),
                peak_force_n=float(row["peak_force_n"]),
                forbidden_rate=float(row["forbidden_rate"])))
            sources[str(file)]=digest(file)
        for name in ("config.json","summary.json","metrics.csv"):
            sources[str(probe/name)]=digest(probe/name)
    for key in ("run","step","seeds","checkpoint_sha256","backend","workspace_radius_m","condition","sample_key"):
        if any(c[key] != configs[0][key] for c in configs):
            raise ValueError("Unpaired probes: "+key)
    if len({r["mode"] for r in records}) != len(records):
        raise ValueError("Duplicate modes would double-count an experiment")
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/"comparison.csv",records)
    write_json(args.output/"manifest.json",dict(source_sha256=sources,
        generator_sha256=digest(Path(__file__)),seeds=configs[0]["seeds"],
        checkpoint_sha256=configs[0]["checkpoint_sha256"],training_updates=0,
        interpretation="same four diagnostic cases; no population significance or learning claim"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels={"mean":"Mean only","inherited_noise":"Original 0.1","std003":"Std 0.03",
        "std001":"Std 0.01","std0003":"Std 0.003"}
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    names=[labels.get(r["mode"],r["mode"]) for r in records]
    for ax,key,title,limit in zip(axes,("success30","pad_hold_sec","wrong_side_fraction"),
            ("30-second strict grasp","Longest strict hold (seconds)","Wrong-side active-frame fraction"),
            (1.08,40.,1.08)):
        vals=[r[key] for r in records]
        ax.bar(np.arange(len(records)),vals,color=["#61727c","#bd5939","#d3973d","#318598","#528346"][:len(records)])
        ax.set(title=title,ylim=(0,limit))
        ax.set_xticks(np.arange(len(records)),names,rotation=30,ha="right")
        for i,(r,v) in enumerate(zip(records,vals)):
            label=f"{r['successes']}/{r['count']}" if key=="success30" else f"{v:.2f}"
            ax.text(i,v+.02*limit,label,ha="center",fontsize=9)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Same BC weights and initial cases; no PPO updates")
    fig.savefig(args.output/"exploration_diagnostic.png",dpi=160)
    plt.close(fig)
    print(json.dumps(records))


if __name__ == "__main__":
    main()
