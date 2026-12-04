#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19
exec >>"$out/queue_s18_full.log" 2>&1
python_cpu=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
export JAX_PLATFORMS=cpu

wait_units() {
  local unit
  for unit in "$@"; do
    while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
  done
}

if [[ ! -s "$out/S18/independent_convergence.json" || ! -s "$out/S18/ball_results.json" ]]; then
  printf '%s S18 native ball waiting for its inputs and available memory\n' "$(date -Is)"
  wait_units paused-fits s18-worker-smoke
  "$python_cpu" scripts/run_s19_s18.py --stage audit
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 15; done
  printf '%s START ball\n' "$(date -Is)"
  "$python_cpu" scripts/run_s19_s18.py --stage ball --physics-workers 2
  printf '%s DONE ball\n' "$(date -Is)"
fi
printf '%s S18 cylinder transfer waiting for available memory\n' "$(date -Is)"
while ! awk '/^MemAvailable:/ {exit ($2 < 4718592)}' /proc/meminfo; do sleep 15; done
printf '%s START cylinder\n' "$(date -Is)"
"$python_cpu" scripts/run_s19_s18.py --stage cylinder --cylinder-workers 2
printf '%s DONE cylinder\n' "$(date -Is)"
