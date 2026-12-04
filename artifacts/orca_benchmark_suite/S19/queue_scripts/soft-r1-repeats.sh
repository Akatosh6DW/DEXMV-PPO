#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/ball/S17_repeats"
exec >>"$out/queue_soft_r1_repeats.log" 2>&1
py="$suite/S17/F01_registered/reproduction/python_cpu"
fit="$suite/S19/ball/S17_map_R1/fit.json"
for repeat in 1 2; do
  for stage in base adapt; do
    while ! awk '/^MemAvailable:/ {exit ($2 < 5767168)}' /proc/meminfo; do sleep 20; done
    name="recovery_s${repeat}_$stage"
    echo "$(date -Is) START soft $name"
    "$py" scripts/run_s19_ball_matrix.py --fit "$fit" --output "$out" --repeats "$repeat" \
      --materials soft --modes recovery --only recovery --stage "$stage" \
      --workers 2 --eval-workers 1 --retry-interrupted
    if [[ "$stage" == base ]]; then
      steps=(0 10240 20480 40960 81920 163840)
    else
      steps=(0 20480 40960 61440)
    fi
    "$py" scripts/evaluate_s19_ball.py --run "$out/soft/$name" --output "$out/soft/heldout_$name" \
      --steps "${steps[@]}" --conditions nominal single compound --workers 2 --resume
    if [[ ! -f "$out/soft/paired_$name.json" ]]; then
      "$py" scripts/report_s19_ball.py --run "$out/soft/$name" --evaluation "$out/soft/heldout_$name" \
        --repeat "$repeat" --output "$out/soft/paired_$name.json"
    fi
    echo "$(date -Is) DONE soft $name"
  done
done
