#!/bin/bash
set -euo pipefail
out=artifacts/orca_benchmark_suite/S17/rigid
mode="$1"
if [[ "$mode" == curriculum ]]; then
  for seed in 0 1 2; do
    source="$out/curriculum_s${seed}_full"
    while [[ ! -s "$source/summary.json" ]]; do sleep 2; done
    /tmp/s17_python scripts/train_s17_ball.py --method pure --seed "$seed" --checkpoint "$source/step_000010240/params.pkl" --start 4300 --count 24 --output "$out/heldout_curriculum_s${seed}" > "/tmp/s17_heldout_curriculum_${seed}.log" 2>&1
  done
else
  for seed in 0 1 2; do
    for stage in base push; do
      source="$out/${mode}_s${seed}_${stage}"
      while [[ ! -s "$source/summary.json" ]]; do sleep 2; done
      for push in 0.0 3.75; do
        label="${mode}_s${seed}_${stage}_test${push}"
        /tmp/s17_python scripts/train_s17_ball.py --method "$mode" --seed "$seed" --checkpoint "$source/step_000020480/params.pkl" --start 4300 --count 24 --issue-push "$push" --output "$out/heldout_$label" > "/tmp/s17_heldout_${label}.log" 2>&1
      done
    done
  done
fi
