#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/ball/S17_repeats"
exec >>"$out/queue_rigid_r1_repeats.log" 2>&1
py="$suite/S17/F01_registered/reproduction/python_cpu"
fit="$suite/S19/ball/S17_map_R1/fit.json"
cgroup=/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice
soft="$cgroup/dexmv-s19-soft-r1-repeats.service/cgroup.events"

echo "$(date -Is) Waiting for the soft-ball replay workers to finish"
while [[ -f "$soft" ]] && awk '/^populated / {exit ($2 != 1)}' "$soft"; do sleep 20; done

for repeat in 1 2; do
  for stage in base adapt; do
    name="recovery_s${repeat}_$stage"
    echo "$(date -Is) Waiting for memory for rigid $name"
    while ! awk '/^MemAvailable:/ {exit ($2 < 3670016)}' /proc/meminfo ||
          ! awk '/^full / {split($2, pressure, "="); exit (pressure[2] >= 0.5)}' /proc/pressure/memory; do
      sleep 15
    done
    echo "$(date -Is) START rigid $name"
    "$py" scripts/run_s19_ball_matrix.py --fit "$fit" --output "$out" --repeats "$repeat" \
      --materials rigid --modes recovery --only recovery --stage "$stage" \
      --workers 2 --eval-workers 1 --retry-interrupted
    if [[ "$stage" == base ]]; then
      steps=(0 10240 20480 40960 81920 163840)
    else
      steps=(0 20480 40960 61440)
    fi
    "$py" scripts/evaluate_s19_ball.py --run "$out/rigid/$name" --output "$out/rigid/heldout_$name" \
      --steps "${steps[@]}" --conditions nominal single compound --workers 2 --resume
    "$py" scripts/report_s19_ball.py --run "$out/rigid/$name" --evaluation "$out/rigid/heldout_$name" \
      --repeat "$repeat" --output "$out/rigid/paired_$name.json"
    echo "$(date -Is) DONE rigid $name"
  done
  "$py" scripts/report_s19_ball_cross_seed.py "$out"
done
