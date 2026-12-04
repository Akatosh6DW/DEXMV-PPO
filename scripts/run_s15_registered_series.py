"""Execute one frozen method series, auditing each completed job before the next."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from run_s15_registered import OUT, ROOT, digest, load_frozen, validate_completed


def ordered_jobs(manifest, method):
    if method not in ("ppo", "guided", "residual"):
        raise ValueError("Unregistered method")
    selected = [(name,job) for name,job in manifest["jobs"].items() if job["method"] == method]
    return sorted(selected,key=lambda item:(item[1]["repeat"],item[1]["stage"] != "base"))


def stats(rows, metric):
    if not rows:
        raise ValueError("Missing measured curve")
    best = max(rows,key=lambda row:float(row[metric]))
    return dict(first=float(rows[0][metric]),last=float(rows[-1][metric]),
        max=float(best[metric]),best_step=int(best["step"]))


def measured_summary(name, job):
    path = OUT/name
    validate_completed(path,job)
    paths = [path/"metrics.csv",path/"robustness_metrics.csv"]
    normal,push = [list(csv.DictReader(p.open())) for p in paths]
    if any([int(r["step"]) for r in rows] != job["steps"] for rows in (normal,push)):
        raise ValueError("Incomplete normal or push callbacks")
    metrics = dict(normal=stats(normal,"success30"),
        push_sustained=stats(push,"clean_sustained_post_event_success"),
        push_continuous30=stats(push,"success30"))
    for label,rows in (("nominal",normal),("push960",push)):
        metrics[label+"_final_quality"] = {key:float(rows[-1][key]) for key in
            ("forbidden_rate","max_penetration_m","peak_force_n","pad_hold_sec")}
    return dict(job=name,metrics=metrics,observed_steps=job["steps"][-1],
        sources={str(p.relative_to(ROOT)):digest(p) for p in paths},
        conclusion="Recorded outcome only; retain the frozen recipe, no performance-based selection")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method",choices=("ppo","guided","residual"),required=True)
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    manifest = load_frozen()
    schedule = ordered_jobs(manifest,args.method)
    if args.dry_run:
        print(json.dumps([name for name,_ in schedule]),flush=True)
        return
    with (OUT/("series_"+args.method+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name,job in schedule:
            command = [sys.executable,str(ROOT/"scripts/run_s15_registered.py"),"--job",name]
            # The one-job executor rejects partial outputs and locks each job.
            subprocess.run(command,cwd=ROOT,check=True)
            record = measured_summary(name,job)
            record.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                scheduler_sha256=digest(Path(__file__)))
            with (OUT/("series_"+args.method+".jsonl")).open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            print("AUDIT "+json.dumps(record),flush=True)


if __name__ == "__main__":
    main()
