"""Audit existing 3.5 runtime, frozen policies and branch replay before E1/E2."""

import argparse
import json
import os
from pathlib import Path
import pickle
import platform
import subprocess
import time
from importlib import metadata

from s13_runtime import ROOT, OUT, Runtime, episode, host, write_json, write_csv, digest
import jax
import numpy as np


def command(argv):
    run = subprocess.run(argv,capture_output=True,text=True)
    return dict(returncode=run.returncode,stdout=run.stdout.strip(),stderr=run.stderr.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"E0")
    parser.add_argument("--seeds",type=int,default=4)
    a = parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    jax.config.update("jax_default_matmul_precision","highest")
    jax.config.update("jax_pmap_shmap_merge",False)
    write_json(a.output/"environment.json",dict(python=platform.python_version(),
        os=platform.platform(),os_release=Path("/etc/os-release").read_text(),
        cpu=command(["lscpu"]),ram=command(["free","-b"]),
        gpu=command(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"]),
        cuda_driver=command(["nvidia-smi"]),
        packages={k:metadata.version(k) for k in ("mujoco","mujoco-mjx","jax","jaxlib","brax","flax","optax")},
        backend=jax.default_backend(),git=command(["git","rev-parse","HEAD"]),
        input_plan_sha256=digest(ROOT/"docs/experiments/S13/下一阶段实验计划_2026-11-18.md"),
        decision="PPO already uses MuJoCo 3.5.0; retain frozen version. Legacy DexMV stays isolated."))
    policies, checks, costs = [],[],[]
    for task in ("S07","S08"):
        for method in ("reference","bc","guided","residual"):
            runtime = Runtime(task,method)
            write_json(a.output/f"{task}_{method}_identity.json",runtime.identity)
            costs.append(dict(task=task,method=method,stage="first_compile",control_steps=0,
                              physics_substeps=0,wall_time_s=runtime.compile_sec))
            for seed in range(131000,131000+a.seeds):
                row,trace,captures = episode(runtime,seed,capture_steps=(180,204))
                policies.append(row)
                costs.append(dict(task=task,method=method,stage="frozen_evaluation",
                    control_steps=row["eval_control_steps"],physics_substeps=row["physics_substeps"],wall_time_s=row["wall_time_s"]))
                print("E0",json.dumps(row),flush=True)
                if method != "residual":
                    continue
                for step,snapshot in captures.items():
                    path=a.output/f"{task}_{seed}_{step}_snapshot.pkl"
                    path.write_bytes(pickle.dumps(snapshot))
                    original = pickle.loads(path.read_bytes())
                    outputs=[]
                    for repeat in range(2):
                        # Interleave another reset and a model mutation, then restore.
                        runtime.reset(seed+987)
                        runtime.env.mj_model.geom_friction[:,0]*=.9
                        state,rng=runtime.restore(original)
                        result=[]
                        started=time.perf_counter();before=runtime.count
                        for k in range(40):
                            action=runtime.action(state,.02,rng)
                            state=runtime.step(state,action)
                            result.append(host(state))
                            if bool(state.done):break
                        costs.append(dict(task=task,method=method,stage="snapshot_replay",
                            control_steps=runtime.count-before,physics_substeps=(runtime.count-before)*10,
                            wall_time_s=time.perf_counter()-started))
                        outputs.append(result)
                    first,second=map(jax.tree_util.tree_leaves,outputs)
                    identical=len(first)==len(second) and all(np.array_equal(x,y) for x,y in zip(first,second))
                    max_error=max((float(np.max(np.abs(x.astype(float)-y.astype(float)),initial=0)) for x,y in zip(first,second)),default=0)
                    checks.append(dict(task=task,seed=seed,anchor_step=step,steps=len(outputs[0]),
                        all_state_leaves_identical=identical,max_abs_error=max_error,
                        full_model_restored=True,snapshot_sha256=digest(path)))
                    write_csv(a.output/"snapshot_replay_check.csv",checks)
                    if not identical:raise AssertionError("Snapshot replay is not deterministic")
            write_csv(a.output/"frozen_policy_evaluation.csv",policies)
            write_csv(a.output/"throughput.csv",costs)
    write_json(a.output/"summary.json",dict(status="passed",policy_episodes=len(policies),
        snapshots=len(checks),control_steps=sum(r["control_steps"] for r in costs),
        physics_substeps=sum(r["physics_substeps"] for r in costs),
        ppo_updates=0,ppo_update_timing="not measured: E0-E2 freeze policies; measure actual updates if E3 is authorized by gate"))


if __name__=="__main__":main()
