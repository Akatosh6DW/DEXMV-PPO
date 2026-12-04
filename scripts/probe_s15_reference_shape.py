"""Separate the calibrated endpoint prior from the reference's temporal shape."""

import argparse
import json
from pathlib import Path
import shutil

import jax
import numpy as np
from probe_s15_assisted import diagnostic_seeds
from s14_assets import model_assets
from s15_controllers import INITIALIZE, evaluator, make_env, zero_mean_copy
from run_s14_job import event_metrics, runner
from s13_runtime import digest, write_csv, write_json


def check_reference_pair(video, linear):
    for field in ("nq","nv","nu"):
        if getattr(video.mj_model,field) != getattr(linear.mj_model,field):
            raise ValueError("Changed model topology")
    np.testing.assert_array_equal(video._config.initial_ctrl,linear._config.initial_ctrl)
    np.testing.assert_array_equal(video.reference_ctrl[-1],linear.reference_ctrl[-1])
    if np.array_equal(video.reference_ctrl,linear.reference_ctrl):
        raise ValueError("Reference-shape intervention has no effect")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True,help="Completed S15 residual base defining the task")
    p.add_argument("--eval-start",type=int,default=164016)
    p.add_argument("--eval-count",type=int,default=4)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    seeds=diagnostic_seeds(args.eval_start,args.eval_count)
    cfg=json.loads((args.run/"run_config.json").read_text())
    summary=json.loads((args.run/"summary.json").read_text())
    if cfg["method"] != "residual" or cfg["s15"]["stage"] != "base" or summary["status"] != "completed":
        p.error("Require a completed residual base as the task source")
    inp=Path(cfg["input"])
    if (digest(inp/"model.xml")!=cfg["model_sha256"] or digest(inp/"reference.npz")!=cfg["reference_sha256"]
            or model_assets(inp/"model.xml")!=cfg["s15"]["model_assets_sha256"]):
        raise ValueError("Changed task assets")
    for name in ("s15_controllers.py","orca_suite_env.py","orca_s06_env.py","orca_s07_env.py"):
        if digest(Path(__file__).with_name(name))!=cfg["source_sha256"][name]:
            raise ValueError("Changed execution source: "+name)
    def environment(variant,condition):
        return make_env("S07",inp/"model.xml","residual",inp/"reference.npz",variant=variant,
            condition=condition,pad_shaping=cfg["pad_shaping"],height_weight=cfg["height_weight"])
    originals=[environment(v,"nominal") for v in ("video","linear")]
    check_reference_pair(*originals)
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),args.output/Path(__file__).name)
    write_json(args.output/"config.json",dict(task_source=str(args.run),seeds=seeds,
        source_config_sha256=digest(args.run/"run_config.json"),backend=jax.default_backend(),
        model_sha256=cfg["model_sha256"],reference_sha256=cfg["reference_sha256"],
        variants=["video","linear"],conditions=["nominal","push960"],
        training_updates=0,learned_policy_used=False,
        intervention="linear closure to SAME calibrated endpoint in 1.5s; all residual actions zero",
        limitation="does not remove endpoint calibration or isolate raw human-video information",
        source_sha256=digest(Path(__file__))))
    np.savez_compressed(args.output/"reference_shapes.npz",
        video=np.asarray(originals[0].reference_ctrl),linear=np.asarray(originals[1].reference_ctrl))
    rows=[]
    for variant in ("video","linear"):
        for condition in ("nominal","push960"):
            env=environment(variant,condition)
            net,params=INITIALIZE(env,0,.1)
            initial,trace=jax.device_get(evaluator(env,net,seeds)(zero_mean_copy(params)))
            if not all(np.isfinite(v).all() for v in trace.values()):
                raise FloatingPointError("Nonfinite reference playback")
            np.testing.assert_array_equal(trace["action"],0)
            row,episodes=runner.summarize(trace,seeds)
            if condition=="push960":
                row.update(event_metrics(trace,episodes,condition))
            row.update(variant=variant,condition=condition,count=len(seeds))
            rows.append(row)
            directory=args.output/variant/condition
            directory.mkdir(parents=True)
            write_json(directory/"episodes.json",episodes)
            np.savez_compressed(directory/"trajectories.npz",**trace)
            np.savez_compressed(directory/"initial_states.npz",qpos=initial,seeds=seeds)
            keys=list(dict.fromkeys(k for r in rows for k in r))
            write_csv(args.output/"metrics.csv",[{k:r.get(k) for k in keys} for r in rows])
            print(json.dumps(row),flush=True)
    write_json(args.output/"summary.json",dict(status="completed",rows=rows,training_updates=0))


if __name__ == "__main__":
    main()
