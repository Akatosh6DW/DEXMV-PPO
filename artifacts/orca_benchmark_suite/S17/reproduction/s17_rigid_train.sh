#!/bin/bash
set -euo pipefail
method="$1"
out=artifacts/orca_benchmark_suite/S17/rigid
for seed in 0 1 2; do
    options=()
    if [[ "$method" == bc ]]; then
        options+=(--dataset "$out/demo_0.0/demonstrations.npz")
    fi
    base="$out/${method}_s${seed}_base"
    /tmp/s17_python scripts/train_s17_ball.py --method "$method" --seed "$seed" --steps 20480 --evals 5 --start 1200 --count 6 --output "$base" "${options[@]}" > "/tmp/s17_${method}_${seed}_base.log" 2>&1
    ckpt="$base/step_000020480/params.pkl"
    /tmp/s17_python scripts/train_s17_ball.py --method "$method" --seed "$seed" --steps 20480 --evals 5 --start 1300 --count 6 --issue-push 3.75 --train-push 3.75 --checkpoint "$ckpt" --output "$out/${method}_s${seed}_push" > "/tmp/s17_${method}_${seed}_push.log" 2>&1
done
