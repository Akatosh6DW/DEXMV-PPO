"""Run one frozen method's held-out evaluations serially, with evidence audits."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from analyze_s15_registered import read_job
from evaluate_s15_registered import checkpoint_steps, locked_evaluation
from run_s15_registered import OUT, ROOT, digest, load_frozen
from run_s15_registered_series import ordered_jobs


def schedule(manifest, method):
    return [(name, job, task) for name, job in ordered_jobs(manifest, method)
            for task in ("curves", "transfer")]


def validate_transfer(config, summary, episodes, name, lock_sha, checkpoint_sha):
    if (config.get("registered_job") != name
            or config.get("evaluation_lock_sha256") != lock_sha
            or config.get("checkpoint_sha256") != checkpoint_sha
            or config.get("seeds") != list(range(162000, 162064))
            or config.get("schedule") != "triple6"
            or config.get("backend") != "cpu"
            or config.get("jax_default_matmul_precision") != "highest"
            or config.get("jax_pmap_shmap_merge") is not False
            or config.get("training_updates") != 0
            or summary.get("status") != "completed"
            or summary.get("training_updates") != 0
            or len(summary.get("rows", [])) != 1):
        raise ValueError("Incomplete or mismatched transfer evaluation")
    if ([e.get("seed") for e in episodes] != config["seeds"]
            or any(type(e.get("clean_multi_event_success")) is not bool for e in episodes)):
        raise ValueError("Missing, duplicate or non-Boolean transfer cases")
    measured = np.mean([e["clean_multi_event_success"] for e in episodes])
    if abs(summary["rows"][0]["clean_multi_event_success"] - measured) > 1e-12:
        raise ValueError("Transfer summary differs from episode evidence")
    return summary["rows"][0]


def audit_output(name, job, task, lock_sha):
    directory = OUT/("heldout" if task == "curves" else "heldout_transfer")/name
    if task == "curves":
        measured, hashes = read_job(name, job, lock_sha)
        for step in checkpoint_steps(job["stage"]):
            for condition in ("nominal", "push960"):
                folder = directory/f"step_{step:09d}"/condition
                provenance = json.loads((folder/"provenance.json").read_text())
                trajectory = folder/"trajectories.npz"
                if digest(trajectory) != provenance["trajectory_sha256"]:
                    raise ValueError("Changed evaluation trajectory: " + str(trajectory))
                hashes[str(trajectory)] = provenance["trajectory_sha256"]
        result = {condition:values.mean(axis=1).tolist() for condition,values in measured.items()}
    else:
        files = [directory/part for part in ("config.json", "summary.json", "episodes.json",
                                             "metrics.csv", "trajectories.npz", "initial_states.npz")]
        config, summary, episodes = [json.loads(p.read_text()) for p in files[:3]]
        result = validate_transfer(config, summary, episodes, name, lock_sha,
            digest(OUT/name/f"step_{job['steps'][-1]:09d}/params.pkl"))
        hashes = {str(p):digest(p) for p in files}
    return dict(job=name, task=task, result=result, source_sha256=hashes,
                evaluation_lock_sha256=lock_sha, timestamp_utc=datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ppo", "guided", "residual"), required=True)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3),
                        help="Process one independent repeat in parallel with other repeats")
    parser.add_argument("--native-workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    def selected(manifest):
        return [(name, job, task) for name, job, task in schedule(manifest, args.method)
                if args.repeat is None or job["repeat"] == args.repeat]

    if args.dry_run:
        print(json.dumps([(name, task) for name, _, task in selected(load_frozen())]))
        return
    manifest, lock_sha = locked_evaluation()
    environment = dict(os.environ, JAX_PLATFORMS="cpu", JAX_DEFAULT_MATMUL_PRECISION="highest",
                       JAX_PMAP_SHMAP_MERGE="false", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    identifier = args.method if args.repeat is None else f"{args.method}_r{args.repeat}"
    with (OUT/f"evaluation_series_{identifier}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, job, task in selected(manifest):
            directory = OUT/("heldout" if task == "curves" else "heldout_transfer")/name
            # A method series and a repeat series may target the same job.
            with (OUT/f"evaluation_{name}_{task}.lock").open("a") as task_lock:
                fcntl.flock(task_lock, fcntl.LOCK_EX)
                if not directory.exists():
                    command = [sys.executable, str(ROOT/"scripts/evaluate_s15_registered.py"),
                               "--job", name, "--task", task, "--native-workers", str(args.native_workers)]
                    subprocess.run(command, cwd=ROOT, env=environment, check=True)
                record = audit_output(name, job, task, lock_sha)
            record["scheduler_sha256"] = digest(Path(__file__))
            with (OUT/f"evaluation_series_{identifier}.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            print("AUDIT "+json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
