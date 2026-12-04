"""Measure early grasp acquisition separately from long-hold success."""

import argparse
import json
from pathlib import Path

import numpy as np
from s13_runtime import digest, write_csv, write_json


def acquisition_rows(trace, seeds):
    rows = []
    for index, seed in enumerate(seeds):
        active = trace["active"][index].astype(bool)
        window = active & (trace["input_time"][index] < 2.)
        if not window.any():
            raise ValueError("No acquisition frames")
        contacts = trace["contacts"][index][window]
        thumb = trace["thumb"][index][window] > 0
        audit = trace["pad_audit"][index][window]
        rows.append(dict(seed=int(seed), observed_steps=int(window.sum()),
            thumb_contact_fraction=float(thumb.mean()),
            broad_pair_fraction=float((thumb & (contacts >= 2)).mean()),
            strict_pair_fraction=float(trace["pad_pair"][index][window].mean()),
            mean_pad_potential=float(audit[:, 4:].mean()),
            wrong_side_contact_fraction=float(np.any(audit[:, 2:4] > 0, axis=1).mean()),
            peak_force_n=float(trace["substep_force_peak"][index][window].max()),
            max_penetration_m=float(trace["substep_penetration"][index][window].max()),
            end_height_change_m=float((trace["cube_z"][index]-trace["spawn_z"][index])[window][-1])))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, sources = [], []
    for run in args.runs:
        cfg = json.loads((run/"run_config.json").read_text())
        for checkpoint in sorted(run.glob("step_*/preview_trajectories.npz")):
            with np.load(checkpoint, allow_pickle=False) as trace:
                count = len(trace["active"])
                seeds = list(range(cfg["eval_start"], cfg["eval_start"]+count))
                if not all(161000 <= s < 161032 for s in seeds):
                    raise ValueError("Use development traces only")
                records = acquisition_rows(trace, seeds)
            step = int(checkpoint.parent.name.removeprefix("step_"))
            rows.extend(dict(run=run.name, method=cfg["method"], step=step, **r) for r in records)
            sources.append(dict(path=str(checkpoint), sha256=digest(checkpoint)))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output/"acquisition.csv", rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["run"], row["step"]), []).append(row)
    aggregate = []
    for (run, step), records in groups.items():
        aggregate.append(dict(run=run, step=step, count=len(records), **{
            key:float(np.mean([r[key] for r in records])) for key in records[0]
            if key not in ("run", "step", "method", "seed")}))
    write_csv(args.output/"means.csv", aggregate)
    write_json(args.output/"manifest.json", dict(sources=sources,
        window="input time < 2s, active frames only; pre-release support is expected",
        scope="diagnostic, not unsupported grasp success"))
    print(json.dumps(aggregate), flush=True)


if __name__ == "__main__":
    main()
