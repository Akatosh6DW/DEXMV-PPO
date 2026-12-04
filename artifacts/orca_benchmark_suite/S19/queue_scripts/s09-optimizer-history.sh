#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/S09/residual_optimizer_history
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
printf '%s waiting for earlier S09 training families\n' "$(date -Is)"
for unit in s09-reference-starts s09-phase-bc; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 30; done
done
"$python_cpu" scripts/run_s19_s09_optimizer_history.py --audit
job_list=$("$python_cpu" scripts/run_s19_s09_optimizer_history.py --list-jobs)
if [[ -z "$job_list" ]]; then exit 1; fi
mapfile -t jobs <<<"$job_list"
for phase in development independent; do
  options=()
  if [[ "$phase" == development ]]; then options=(--development-only); fi
  for job in "${jobs[@]}"; do
    while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
    printf '%s START %s %s\n' "$(date -Is)" "$job" "$phase"
    "$python_cpu" scripts/run_s19_s09_optimizer_history.py --job "$job" "${options[@]}"
  done
done
