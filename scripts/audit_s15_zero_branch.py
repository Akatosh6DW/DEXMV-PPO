"""Audit actual saved trained-parent versus zero-corrector execution traces."""

import argparse
import json
from pathlib import Path
import numpy as np
from s13_runtime import digest, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adaptation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.adaptation/"run_config.json").read_text())
    meta = cfg["s15"]
    parent_path = Path(meta["parent_checkpoint"])
    if digest(parent_path) != meta["parent_sha256"]:
        raise ValueError("Changed parent")
    parent_dir = parent_path.parent
    initial = args.adaptation/"step_000000000"
    results = []
    for name, episode_name, metric in (("preview_trajectories.npz", "episodes.json", "success30"),
            ("push960_preview.npz", "push960_episodes.json", "clean_sustained_post_event_success")):
        parent_ep = json.loads((parent_dir/episode_name).read_text())
        initial_ep = json.loads((initial/episode_name).read_text())
        if [e["seed"] for e in parent_ep] != [e["seed"] for e in initial_ep]:
            raise ValueError("Different cases")
        with np.load(parent_dir/name) as old, np.load(initial/name) as new:
            if np.any(new["correction_requested"] != 0) or np.any(new["correction_realized"] != 0):
                raise ValueError("This is not a zero-correction baseline")
            fields = {}
            for field in ("qpos", "qvel", "ctrl", "obs", "applied_force"):
                if old[field].shape != new[field].shape:
                    raise ValueError("Trace shape mismatch")
                difference = np.abs(old[field].astype(float)-new[field].astype(float))
                hits = np.argwhere(difference > 0)
                fields[field] = dict(max_abs=float(difference.max()),
                    max_before_3s=float(difference[:, :60].max()),
                    first_case_step_component=hits[0].tolist() if len(hits) else None)
            results.append(dict(trace=name, saved_case_count=len(old["qpos"]),
                parent_count=sum(e[metric] for e in parent_ep), zero_branch_count=sum(e[metric] for e in initial_ep),
                n=len(parent_ep), metric=metric, differences=fields,
                gained=[a["seed"] for a,b in zip(initial_ep,parent_ep) if a[metric] and not b[metric]],
                lost=[a["seed"] for a,b in zip(initial_ep,parent_ep) if b[metric] and not a[metric]],
                parent_trace_sha256=digest(parent_dir/name), zero_trace_sha256=digest(initial/name)))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(scope="Zero-correction execution graph diagnostic, no learning benefit", results=results,
        parent_sha256=meta["parent_sha256"], config_sha256=digest(args.adaptation/"run_config.json"),
        source_sha256=digest(Path(__file__)))
    write_json(args.output/"audit.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
