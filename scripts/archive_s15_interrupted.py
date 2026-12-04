"""Preserve an interrupted registered attempt before a same-recipe fresh retry."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from audit_s15_training_cost import inspect_run
from run_s15_registered import OUT, ROOT, digest, load_frozen


def archive(name, exit_code, reason):
    manifest = load_frozen()
    if name not in manifest["jobs"] or exit_code == 0 or not reason.strip():
        raise ValueError("Require a registered job and explicit interruption evidence")
    with (OUT/(name+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = OUT/name
        if (source/"summary.json").exists():
            raise ValueError("Refuse to archive a completed or summarized attempt")
        measured = inspect_run(source)
        if measured["observed_online_steps"] >= manifest["jobs"][name]["steps"][-1]:
            raise ValueError("Final budget reached: inspect completion before retrying")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = OUT/"interrupted_attempts"/(name+"_"+stamp)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        initializer = source.with_name(source.name+"_initialization")
        if initializer.exists():
            initializer.rename(source/"original_initialization")
        hashes = {str(p.relative_to(source)):digest(p) for p in sorted(source.rglob("*")) if p.is_file()}
        record = dict(job=name, original_output=str(source), archive_output=str(destination),
            archived_at_utc=stamp, exit_code=exit_code, reason=reason,
            observed_cost=measured, file_sha256=hashes, protocol_sha256=digest(OUT/"protocol.json"),
            retry_rule="Same seed and frozen command from scratch; not optimizer-state continuation",
            performance_selection=False, tool_sha256=digest(Path(__file__)))
        # Store provenance inside the original directory before the atomic rename.
        with (source/"interruption.json").open("x") as stream:
            stream.write(json.dumps(record, indent=2)+"\n")
        source.rename(destination)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--exit-code", type=int, help="Omit when the exit code was not recorded")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    result = archive(args.job, args.exit_code, args.reason)
    print(json.dumps({k:result[k] for k in ("job","archive_output","exit_code","retry_rule")}), flush=True)


if __name__ == "__main__":
    main()
