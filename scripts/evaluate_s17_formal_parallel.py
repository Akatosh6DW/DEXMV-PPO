"""Evaluate the tail of the frozen held-out grid while the serial runner scores its head.

Both readers share the same locked weights and native evaluator. The tail writes
to private directories and publishes a whole case at once, so the main runner
can verify and skip completed cases.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from run_s17_formal import PLAN, RUN, eval_tasks, load_protocol, read_json, sha
from s17_formal_control import HELDOUT, MATERIALS
from s17_formal_replay import evaluate, load_layers, pool


def until_locked(material):
    lock = RUN/material/"evaluation_lock.json"
    with (RUN/"series.lock").open("r") as stream:
        while not lock.is_file():
            try:
                fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(5)
            else:
                raise RuntimeError("Confirmed the registered series stopped before this evaluation lock")
    # The series writes a small JSON document immediately before its first case.
    deadline = time.monotonic()+5.
    while True:
        try:
            return read_json(lock)
        except ValueError:
            if time.monotonic()>=deadline:
                raise
            time.sleep(.1)


def evaluate_tail(material, tasks, start, stride, split):
    folder = RUN/material
    cases = folder/"heldout"
    executor = pool(split)
    try:
        for i in range(len(tasks)-1-start,-1,-stride):
            name, condition, method, checkpoint, parent, incremental, linear = tasks[i]
            target = cases/name
            if (target/"summary.json").is_file():
                continue
            earliest = next((j for j,t in enumerate(tasks) if not (cases/t[0]/"summary.json").is_file()), len(tasks))
            if i-earliest<12:
                return
            target.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(prefix="s17-case-",dir=folder) as pending:
                staged = Path(pending)/"case"
                summary = evaluate(executor,plan=PLAN,material=material,condition=condition,method=method,
                    layers=load_layers(checkpoint),seeds=HELDOUT,directory=staged,parent=load_layers(parent),
                    incremental=incremental,linear=linear)
                if target.exists():
                    continue
                try:
                    os.rename(staged,target)
                except OSError as error:
                    if error.errno in (errno.EEXIST,errno.ENOTEMPTY):
                        continue
                    raise
            field = "delivery" if condition=="nominal" else "sustained"
            print("HELDOUT_TAIL",material,name,field,summary[field],flush=True)
    finally:
        executor.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--material",choices=MATERIALS)
    parser.add_argument("--shards",type=int,default=2)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    load_protocol()
    for material in ((args.material,) if args.material else MATERIALS):
        folder = RUN/material
        if (folder/"evaluation_complete.json").is_file():
            continue
        lock=until_locked(material)
        tasks=list(eval_tasks(material))
        if (lock["heldout"]!=list(HELDOUT) or lock["protocol_sha256"]!=sha(RUN/"protocol.json")
                or lock["named_cases"]!=[t[0] for t in tasks]):
            raise ValueError("Evaluation lock differs from registered inputs")
        for path,expected in lock["weights"].items():
            if sha(RUN/path)!=expected:
                raise ValueError(f"Unexpected checkpoint {path}")
        with ThreadPoolExecutor(max_workers=args.shards) as lanes:
            futures=[lanes.submit(evaluate_tail,material,tasks,start,args.shards,args.workers)
                     for start in range(args.shards)]
            for task in futures:
                task.result()


if __name__=="__main__":
    main()
