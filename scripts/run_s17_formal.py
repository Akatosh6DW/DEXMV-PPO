"""Freeze S17 protocol, execute its registered jobs and evaluate fixed weights."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

from probe_s17_ball import save_json
from s17_ball import BASE, OUT
from s17_formal_control import (BASE_EVAL, BASE_STEPS, COURSE, COURSE_STEPS, HELDOUT, INTERVAL, MATERIAL,
                                MATERIALS, METHODS, PUSH_EVAL, PUSH_STEPS, REPLICATES, TEACHER_SEEDS)
from s17_formal_replay import evaluate, load_layers, pool

ROOT = Path(__file__).resolve().parents[1]
RUN = OUT/"F01_registered"
PLAN = OUT/"inputs/grasp_plan.json"
PROTOCOL = ROOT/"docs/experiments/S17/正式协议.md"
CHECKPOINT = "step_{:09d}/params.pkl"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def preregistered_jobs():
    result = {}
    for material in MATERIALS:
        folder = RUN/material
        for repeat in REPLICATES:
            for method in METHODS:
                base = f"{method}_s{repeat}_base"
                adapt = f"{method}_s{repeat}_adapt"
                for label, stage, steps, offset in ((base,"base",BASE_STEPS,0), (adapt,"adapt",PUSH_STEPS,10)):
                    args = ["--material",material,"--method",method,"--steps",str(steps),
                            "--seed",str(17011+repeat+offset),"--output",str(folder/label)]
                    if stage=="adapt":
                        args += ["--parent",str(folder/base/CHECKPOINT.format(BASE_STEPS))]
                    elif method=="bc":
                        args += ["--dataset",str(folder/"teacher/trajectories.npz")]
                    result[f"{material}/{label}"] = dict(stage=stage, steps=steps, method=method,
                        commands=args, depends=f"{material}/{base}" if stage=="adapt" else None)
            for arm, schedule in (("course", COURSE), ("matched", (1.,)*len(COURSE))):
                previous = None
                for level, course in enumerate(schedule):
                    label = f"{arm}_s{repeat}_p{level}"
                    args = ["--material",material,"--method","pure","--steps",str(COURSE_STEPS),
                            "--seed",str(17031+repeat+level*10),"--output",str(folder/label),
                            "--incremental","--course",str(course)]
                    if previous:
                        args += ["--init",str(RUN/previous/CHECKPOINT.format(COURSE_STEPS))]
                    key = f"{material}/{label}"
                    result[key] = dict(stage=arm, steps=COURSE_STEPS, method="pure",
                                       commands=args, depends=previous)
                    previous = key
    return result


def frozen_sources():
    scripts = ["run_s17_formal.py", "s17_formal_control.py", "train_s17_formal.py",
               "s17_formal_replay.py", "s17_ball.py", "s17_ball_worker.py", "probe_s17_ball.py",
               "s12_soft.py", "s12_physics_worker.py", "s12_physics_pool.py",
               "train_s17_ball.py", "train_orca_comparison.py", "train_orca_matched.py", "orca_native_physics.py"]
    checks = [ROOT/"scripts"/script for script in scripts]
    checks += [BASE, PLAN, PROTOCOL, OUT/"source/kit3334_preview.webm", OUT/"inputs/source_and_selection.json"]
    for mesh in ET.parse(BASE).getroot().iter("mesh"):
        if mesh.get("file"):
            checks.append(BASE.parent/mesh.get("file"))
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in sorted(set(checks))}


def freeze():
    RUN.mkdir(parents=True, exist_ok=False)
    protocol = RUN/"protocol.json"
    save_json(protocol, dict(created=datetime.now(timezone.utc).isoformat(), version=1,
        jobs=preregistered_jobs(), materials=MATERIAL, heldout=list(HELDOUT), teacher=list(TEACHER_SEEDS),
        sources=frozen_sources(), checkpoints=dict(base=list(BASE_EVAL),adapt=list(PUSH_EVAL))))
    (RUN/"protocol.sha256").write_text(sha(protocol)+"\n")
    return read_json(protocol)


def load_protocol():
    path = RUN/"protocol.json"
    if sha(path)!=(RUN/"protocol.sha256").read_text().strip():
        raise ValueError("The registered protocol has changed")
    value = read_json(path)
    if value["jobs"]!=preregistered_jobs() or value["sources"]!=frozen_sources():
        raise ValueError("A registered command, input, or source has changed")
    return value


def prepare(material):
    folder = RUN/material/"teacher"
    manifest = folder/"manifest.json"
    dataset = folder/"trajectories.npz"
    if manifest.is_file():
        if sha(dataset)!=read_json(manifest)["sha256"]:
            raise ValueError("Teacher data changed after preparation")
        return
    folder.mkdir(parents=True, exist_ok=True)
    executor = pool(8)
    try:
        items = executor.map("demonstrate", [(str(PLAN),material,seed) for seed in TEACHER_SEEDS])
    finally:
        executor.close()
    episodes = [episode for episode, _, _ in items]
    kept = [(obs, act) for ep, obs, act in items if ep["delivery"]]
    if len(kept)<8:
        raise ValueError(f"{material} produced only {len(kept)} qualifying teacher episodes")
    obs, act = map(np.stack, zip(*kept))
    np.savez_compressed(dataset, obs=obs, action=act)
    save_json(folder/"episodes.json", episodes)
    save_json(manifest, dict(sha256=sha(dataset), attempted=len(items), accepted=len(kept),
        control_steps=sum(round(ep["simulated_sec"]/.05) for ep in episodes),
        plan_sha256=sha(PLAN), source=read_json(OUT/"inputs/source_and_selection.json")))
    print("TEACHER", material, len(kept), "/", len(items), flush=True)


def validate_job(key, job):
    folder = RUN/key
    summary = read_json(folder/"summary.json")
    if (summary["status"]!="completed" or
        [r["step"] for r in summary["rows"]]!=list(range(0,job["steps"]+1,INTERVAL))):
        raise ValueError(f"Incomplete registered curve: {key}")
    for step in range(0,job["steps"]+1,INTERVAL):
        directory = folder/f"step_{step:09d}"
        for rel in ("params.pkl","nominal/episodes.json","single/episodes.json"):
            if not (directory/rel).is_file():
                raise ValueError(f"Missing {key}/{directory.name}/{rel}")
    return summary


def launch(key, jobs):
    job = jobs[key]
    folder = RUN/key
    if (folder/"summary.json").is_file():
        return validate_job(key, job)
    if job["depends"]:
        validate_job(job["depends"], jobs[job["depends"]])
    log_name = key.replace("/","_")
    for attempt in range(1,4):
        if folder.exists():
            archive = RUN/"interrupted"/f"{log_name}_{time.time_ns()}"
            archive.parent.mkdir(exist_ok=True)
            shutil.move(folder, archive)
        audit = RUN/"logs"/f"{log_name}.{time.time_ns()}.log"
        with audit.open("x") as stream:
            process = subprocess.Popen([sys.executable,"-u","scripts/train_s17_formal.py",*job["commands"]],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            print("START", key, f"pid={process.pid}", f"attempt={attempt}", flush=True)
            code = process.wait()
        if code==0:
            summary = validate_job(key, job)
            print("DONE", key, json.dumps(summary["metrics"]), flush=True)
            return summary
        print("FAILED", key, code, audit.name, flush=True)
        if code not in (-9, -15, 137, 143):
            break
    raise RuntimeError(f"Registered job failed: {key}, see {audit}")


def train_material(material, jobs, parallel):
    prepare(material)
    remaining = {key for key in jobs if key.startswith(material+"/")}
    while remaining:
        ready = sorted(key for key in remaining if jobs[key]["depends"] not in remaining)
        if not ready:
            raise RuntimeError("Registered job dependency cycle")
        with ThreadPoolExecutor(max_workers=parallel) as workers:
            list(workers.map(lambda key:launch(key, jobs), ready))
        remaining.difference_update(ready)


def eval_tasks(material):
    folder = RUN/material
    for method in METHODS:
        for repeat in REPLICATES:
            base = folder/f"{method}_s{repeat}_base"
            adapt = folder/f"{method}_s{repeat}_adapt"
            parent = base/CHECKPOINT.format(BASE_STEPS)
            for stage, run, steps, composed in (("base", base, BASE_EVAL, None),
                                                ("adapt", adapt, PUSH_EVAL, parent)):
                for step in steps:
                    name = f"{method}_s{repeat}_{stage}/{step:09d}"
                    checkpoint = run/CHECKPOINT.format(step)
                    for condition in ("nominal", "single"):
                        yield (f"{name}/{condition}",condition,method,checkpoint,composed,False,False)
                    if step==steps[-1]:
                        yield (f"{name}/compound","compound",method,checkpoint,composed,False,False)
    for arm in ("course", "matched"):
        for repeat in REPLICATES:
            for level in range(len(COURSE)):
                checkpoint = folder/f"{arm}_s{repeat}_p{level}"/CHECKPOINT.format(COURSE_STEPS)
                yield (f"{arm}_s{repeat}_p{level}/nominal","nominal","pure",checkpoint,None,True,False)
    for name, linear in (("reference",False),("linear_reference",True)):
        for condition in ("nominal","single","compound"):
            yield (f"{name}/{condition}",condition,"residual",None,None,False,linear)


def eval_material(material, jobs):
    for key, job in jobs.items():
        if key.startswith(material+"/"):
            validate_job(key, job)
    tasks = list(eval_tasks(material))
    teacher=(RUN/material/"teacher/trajectories.npz")
    checkpoints = sorted({p for task in tasks for p in task[3:5] if p is not None}|{teacher})
    folder = RUN/material
    lock = folder/"evaluation_lock.json"
    data = dict(protocol_sha256=sha(RUN/"protocol.json"), heldout=list(HELDOUT),
                weights={str(p.relative_to(RUN)):sha(p) for p in checkpoints},
                named_cases=[t[0] for t in tasks])
    if lock.exists():
        if read_json(lock)!=data:
            raise ValueError(f"{material} evaluation lock changed")
    else:
        save_json(lock,data)
    executor=pool(8)
    try:
        for case, condition, method, checkpoint, parent, incremental, linear in tasks:
            target = folder/"heldout"/case
            if (target/"summary.json").is_file():
                if len(read_json(target/"episodes.json"))!=len(HELDOUT):
                    raise ValueError(f"Incomplete held-out data: {target}")
                continue
            metrics = evaluate(executor, plan=PLAN, material=material, condition=condition,
                method=method, layers=load_layers(checkpoint), parent=load_layers(parent),
                seeds=HELDOUT, directory=target, incremental=incremental, linear=linear)
            field="delivery" if condition=="nominal" else "sustained"
            print("HELDOUT",material,case,field,metrics[field],flush=True)
    finally:
        executor.close()
    save_json(folder/"evaluation_complete.json", dict(conditions=len(tasks), cases=len(tasks)*len(HELDOUT),
                  lock_sha256=sha(lock)))


def main():
    parser=ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze",action="store_true")
    mode.add_argument("--audit",action="store_true")
    mode.add_argument("--series",action="store_true")
    parser.add_argument("--parallel",type=int,default=2)
    args=parser.parse_args()
    if args.freeze:
        protocol=freeze()
    else:
        protocol=load_protocol()
    print("PROTOCOL",len(protocol["jobs"]),sha(RUN/"protocol.json"),flush=True)
    if not args.series:
        return
    (RUN/"logs").mkdir(exist_ok=True)
    with (RUN/"series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for material in MATERIALS:
            train_material(material, protocol["jobs"], args.parallel)
            eval_material(material, protocol["jobs"])
            print("MATERIAL_COMPLETE",material,flush=True)
        print("SERIES_COMPLETE",flush=True)


if __name__ == "__main__":
    main()
