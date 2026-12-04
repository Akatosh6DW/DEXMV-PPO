"""Measure recorded tactile-channel saturation, not inferred total grip force."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--steps",type=int,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    config_path = args.run/"run_config.json"
    cfg = json.loads(config_path.read_text())
    source = Path(__file__).with_name("orca_matched_env.py")
    if cfg["actor_dim"] != 123 or digest(source) != cfg["source_sha256"][source.name]:
        raise ValueError("Observation implementation changed")
    rows,sources = [],[config_path,source,Path(__file__)]
    for step in args.steps:
        directory = args.run/f"step_{step:09d}"
        path = directory/"push960_preview.npz"
        episodes_path = directory/"push960_episodes.json"
        episodes = json.loads(episodes_path.read_text())
        with np.load(path,allow_pickle=False) as trace:
            if trace["obs"].shape[-1] != 123 or not trace["alive"][:,120:200].all():
                raise ValueError("Missing full pre-push observation window")
            np.testing.assert_array_equal(trace["applied_force"][:,:200],0)
            # S15 actor: 95 task + 18 reference/time + 5 loads + 5 touch flags.
            touch = trace["obs"][:,120:200,113:118]
            if not np.isfinite(touch).all() or (touch<0).any() or (touch>1).any():
                raise ValueError("Tactile values outside the audited normalized range")
            for i in range(len(touch)):
                seed = episodes[i]["seed"]
                if not 161000 <= seed < 161032:
                    raise ValueError("Development previews only")
                for j,finger in enumerate(("thumb","index","middle","ring","pinky")):
                    rows.append(dict(step=step,seed=seed,finger=finger,
                        mean_normalized_load=float(touch[i,:,j].mean()),
                        near_clip_step_fraction=float(np.mean(touch[i,:,j]>=.999))))
        sources.extend((path,episodes_path))
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"tactile_range.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(scope="intermediate development trace diagnosis, no intervention or held-out evaluation",
        input_time_window_sec=[6.,10.],force_clip_n=5.,normalized_near_clip_threshold=.999,
        control_step_delay_sec=.05,exponential_filter_weight=.5,
        limitations=["Step fractions are descriptive, not independent cases",
            "Finger sensor sums and contact peak force are different quantities",
            "Saturation alone does not prove the cause of failure or a benefit from changing the sensor"],
        sources={str(p):digest(p) for p in sources})
    (args.output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(rows=len(rows),steps=args.steps)),flush=True)


if __name__ == "__main__":
    main()
