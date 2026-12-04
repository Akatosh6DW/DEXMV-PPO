#!/bin/bash
set -euo pipefail
method="$1"
out=artifacts/orca_benchmark_suite/S17/soft
n=(--young 10000 --timestep .001 --damping .00025 --preload .5)
options=()
if [[ "$method" == bc ]]; then
    demo="$out/demo_0.0/demonstrations.npz"
    for i in {1..90}; do if [[ -s "$demo" ]]; then break; fi; sleep 2; done
    test -s "$demo"
    options+=(--dataset "$demo")
fi
for seed in 0 1; do
    base="$out/${method}_s${seed}_base"
    /tmp/s17_python scripts/train_s17_ball.py --method "$method" --seed "$seed" --steps 10240 --evals 3 --start 1200 --count 4 --output "$base" "${n[@]}" "${options[@]}" > "/tmp/s17_soft_${method}_${seed}_base.log" 2>&1
    /tmp/s17_python scripts/train_s17_ball.py --method "$method" --seed "$seed" --steps 10240 --evals 3 --start 1300 --count 4 --issue-push .8 --train-push .8 --checkpoint "$base/step_000010240/params.pkl" --output "$out/${method}_s${seed}_push" "${n[@]}" > "/tmp/s17_soft_${method}_${seed}_push.log" 2>&1
done
