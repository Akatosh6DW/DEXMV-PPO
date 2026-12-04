#!/bin/bash
set -euo pipefail
out=artifacts/orca_benchmark_suite/S17/soft
mode="$1"
n=(--young 10000 --timestep .001 --damping .00025 --preload .5)
for seed in 0 1; do
  for stage in base push; do
    source="$out/${mode}_s${seed}_${stage}"
    while [[ ! -s "$source/summary.json" ]]; do sleep 2; done
    for push in 0.0 0.8; do
      label="${mode}_s${seed}_${stage}_test${push}"
      /tmp/s17_python scripts/train_s17_ball.py --method "$mode" --seed "$seed" --checkpoint "$source/step_000010240/params.pkl" --start 4300 --count 12 --issue-push "$push" --output "$out/heldout_$label" "${n[@]}" > "/tmp/s17_heldout_soft_${label}.log" 2>&1
    done
  done
done
