"""Independent correction of the compound contact-friction mixing rule.

The registered sphere-only variation stays available as a separate control.
Train-time physics, policies, seeds, forces, and transfer scoring are reused.
"""

from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import sys
import time
import traceback

import mujoco
import numpy as np

from probe_s17_ball import load_plan, save_json
from run_s17_formal import PLAN, RUN, eval_tasks, load_protocol, read_json, sha
from s12_physics_pool import PhysicsPool
from s12_physics_worker import read_message, write_message
from s17_ball import BallGrasp
from s17_formal_control import HELDOUT, MATERIALS
from s17_formal_replay import SWEEP, condition_args, evaluate, evaluate_one, load_layers

SCALE = .6


def effective_model(plan, material):
    sim = BallGrasp(plan, **condition_args(material, "compound"))
    m = sim.model
    hand_and_support = np.flatnonzero((m.geom_contype!=0)&(np.arange(m.ngeom)!=sim.ball_geom))
    m.geom_friction[hand_and_support,0] *= SCALE
    return sim


def run_case(args):
    path, material, condition = args[:3]
    if condition != "compound":
        raise ValueError("Effective-friction correction supports only the compound transfer")
    key = (path, material, condition)
    if key not in SWEEP:
        SWEEP[key] = effective_model(load_plan(path),material)
    return evaluate_one(args)


def lock_when_ready(material):
    lock = RUN/material/"evaluation_lock.json"
    with (RUN/"series.lock").open("r") as suite:
        while not lock.exists():
            try:
                fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(5)
            else:
                raise RuntimeError("The registered training series stopped before the weight lock")
    for _ in range(20):
        try:
            return read_json(lock)
        except json.JSONDecodeError:
            time.sleep(.1)
    return read_json(lock)


def protocol_path():
    return RUN/"effective_friction_protocol.json"


def protocol():
    return dict(original_protocol_sha256=sha(RUN/"protocol.json"), scale=SCALE,
        heldout=list(HELDOUT), source_sha256=sha(__file__),
        purpose="ensure effective sliding friction is reduced for both colliding surfaces",
        cases={material:[t[0] for t in eval_tasks(material) if t[1]=="compound"] for material in MATERIALS})


def run_study():
    load_protocol()
    if read_json(protocol_path())!=protocol():
        raise ValueError("Effective-friction evaluation protocol changed")
    for material in MATERIALS:
        data = lock_when_ready(material)
        if data["protocol_sha256"]!=sha(RUN/"protocol.json") or data["heldout"]!=list(HELDOUT):
            raise ValueError("Frozen parent lock rejected")
        root = RUN/material/"heldout_effective_friction"
        executor = PhysicsPool({},8,Path(__file__))
        try:
            for case, condition, method, checkpoint, parent, incremental, linear in eval_tasks(material):
                if condition != "compound":
                    continue
                for path in (checkpoint,parent):
                    if path is not None and data["weights"][str(path.relative_to(RUN))]!=sha(path):
                        raise ValueError(f"Unexpected frozen policy {path}")
                target = root/case
                if (target/"summary.json").exists():
                    if [r["seed"] for r in read_json(target/"episodes.json")]!=list(HELDOUT):
                        raise ValueError(f"Unexpected episodes in {target}")
                    continue
                result = evaluate(executor,plan=PLAN,material=material,condition=condition,
                                  method=method,layers=load_layers(checkpoint),parent=load_layers(parent),
                                  seeds=HELDOUT,directory=target,incremental=incremental,linear=linear)
                print("EFFECTIVE_FRICTION",material,case,result["sustained"],flush=True)
        finally:
            executor.close()
        save_json(root/"complete.json",dict(protocol_sha256=sha(protocol_path()),weight_lock_sha256=
                  sha(RUN/material/"evaluation_lock.json"),conditions=len(protocol()["cases"][material])))


def worker():
    mujoco.set_mju_user_warning(lambda message: print(message,file=sys.stderr,flush=True))
    config=read_message(sys.stdin.buffer)
    write_message(sys.stdout.buffer,dict(ready=True,config=config))
    while True:
        try:
            mode,batch=read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            if mode!="evaluate":
                raise ValueError(mode)
            write_message(sys.stdout.buffer,dict(result=[run_case(args) for args in batch]))
        except Exception:
            write_message(sys.stdout.buffer,dict(error=traceback.format_exc()))


def main():
    parser=ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze",action="store_true")
    mode.add_argument("--series",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        load_protocol()
        if any((RUN/m/"evaluation_lock.json").exists() for m in MATERIALS):
            raise ValueError("Freeze the transfer correction before the held-out runs")
        if protocol_path().exists():
            raise ValueError("Effective friction protocol is already frozen")
        save_json(protocol_path(),protocol())
        print("EFFECTIVE_FRICTION_PROTOCOL",sha(protocol_path()))
    else:
        with (RUN/"effective_friction.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run_study()


if __name__=="__main__":
    worker() if len(sys.argv)==1 else main()
