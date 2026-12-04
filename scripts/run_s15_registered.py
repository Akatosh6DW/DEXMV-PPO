"""Freeze and execute the S15 paired-repeat protocol without retuning per run."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/orca_benchmark_suite/S15/F01_registered"
INPUT = "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
DATA = "artifacts/orca_benchmark_suite/S15/D00_reference_demonstrations/trajectories.npz"
PROTOCOL = "docs/experiments/S15/registered_protocol.md"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    result = {}
    for repeat, seed in enumerate((16011, 16012, 16013), 1):
        for method in ("ppo", "guided", "residual"):
            base = f"base_{method}_s{seed}"
            for stage in ("base", "adapt"):
                name = base if stage == "base" else f"adapt_{method}_s{seed+10}"
                entry = "run_s15_bc_transition.py" if stage == "base" and method == "guided" else "run_s15_job.py"
                steps = 163840 if stage == "base" else 61440
                args = [f"scripts/{entry}", "--stage", stage, "--input", INPUT,
                    "--output", str((OUT/name).relative_to(ROOT)), "--method", method,
                    "--steps", str(steps), "--evals", str(steps//10240+1),
                    "--eval-count", "8", "--eval-start", "161000", "--seed",
                    str(seed if stage == "base" else seed+10), "--learning-rate", ".00003",
                    "--critic-lr", ".0003", "--std", ".1", "--pad-shaping", "2", "--height-weight", "5"]
                if stage == "base" and method == "guided":
                    args += ["--dataset", DATA, "--bc-updates", "4000"]
                if stage == "adapt":
                    args += ["--train-condition", "push960", "--base-checkpoint",
                        str((OUT/base/"step_000163840/params.pkl").relative_to(ROOT))]
                result[name] = dict(stage=stage, method=method, repeat=repeat, args=args,
                    prerequisite=base if stage == "adapt" else None,
                    steps=list(range(0, steps+1, 10240)))
    return result


def validate_completed(path, job):
    summary = json.loads((path/"summary.json").read_text())
    config = json.loads((path/"run_config.json").read_text())
    if (summary.get("status") != "completed" or summary.get("final_step") != job["steps"][-1]
            or [r["step"] for r in summary["rows"]] != job["steps"]):
        raise ValueError("Incomplete or unexpected checkpoint schedule: " + str(path))
    if config["method"] != job["method"] or config["s15"]["stage"] != job["stage"]:
        raise ValueError("Unexpected method/stage")
    for step in job["steps"]:
        for name in ("params.pkl", "episodes.json", "push960_episodes.json"):
            if not (path/f"step_{step:09d}"/name).is_file():
                raise ValueError("Missing scheduled artifact")


def freeze():
    # Pin the actual transitive source list already snapshotted by the runner.
    old = ROOT/"artifacts/orca_benchmark_suite/S15/B01_base_guided_transition_s16001/run_config.json"
    config = json.loads(old.read_text())
    paths = {"scripts/"+name for name in config["source_sha256"]}
    paths.update(("scripts/run_s15_registered.py", PROTOCOL, DATA,
                  INPUT+"/model.xml", INPUT+"/reference.npz"))
    paths.update(str(Path(name).relative_to(ROOT)) for name in config["s15"]["model_assets_sha256"])
    hashes = {name:digest(ROOT/name) for name in sorted(paths)}
    manifest = dict(version=1, frozen_at=datetime.now(timezone.utc).isoformat(),
        scope="registered independent training repeats; not an outcome claim",
        hashes=hashes, jobs=jobs(), heldout_seeds=list(range(162000, 162064)),
        training_seeds=[16011,16012,16013], adaptation_seeds=[16021,16022,16023])
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT/"protocol.json"
    path.write_text(json.dumps(manifest, indent=2)+"\n")
    (OUT/"protocol.sha256").write_text(digest(path)+"\n")
    return manifest


def load_frozen():
    path = OUT/"protocol.json"
    if digest(path) != (OUT/"protocol.sha256").read_text().strip():
        raise ValueError("Protocol changed after freezing")
    manifest = json.loads(path.read_text())
    if manifest["jobs"] != jobs():
        raise ValueError("Planned commands changed")
    for name, expected in manifest["hashes"].items():
        if digest(ROOT/name) != expected:
            raise ValueError("Frozen input/source changed: "+name)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--job", choices=jobs())
    args = parser.parse_args()
    manifest = freeze() if args.freeze else load_frozen()
    if not args.job:
        print(json.dumps(dict(frozen=manifest["frozen_at"], jobs=len(manifest["jobs"]),
                             source_files=len(manifest["hashes"]))), flush=True)
        return
    job = manifest["jobs"][args.job]
    with (OUT/(args.job+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT/args.job
        if path.exists():
            validate_completed(path, job)
            print("Already completed; not rerunning " + args.job, flush=True)
            return
        if job["prerequisite"]:
            name = job["prerequisite"]
            validate_completed(OUT/name, manifest["jobs"][name])
        command = [sys.executable, *job["args"]]
        print(json.dumps(dict(job=args.job, command=command)), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        validate_completed(path, job)
        print("Verified completed " + args.job, flush=True)


if __name__ == "__main__":
    main()
