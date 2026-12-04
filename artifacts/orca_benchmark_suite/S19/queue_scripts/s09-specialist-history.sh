#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/S09/specialist_history"
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"

printf '%s waiting for S09 demonstration training and residual runs\n' "$(date -Is)"
for stage in s09-phase-bc s09-optimizer-history; do
  while systemctl --user is-active --quiet "dexmv-s19-$stage.service"; do sleep 30; done
done
"$python_cpu" scripts/run_s19_s09_specialist_history.py --audit
job_list=$("$python_cpu" scripts/run_s19_s09_specialist_history.py --list-jobs)
if [[ -z "$job_list" ]]; then exit 1; fi
mapfile -t jobs <<<"$job_list"
for job in "${jobs[@]}"; do
  for arm in original recovery; do
    while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
    printf '%s START %s %s\n' "$(date -Is)" "$job" "$arm"
    "$python_cpu" scripts/run_s19_s09_specialist_history.py --job "$job" --arm "$arm"
  done
done
for arm in original recovery; do
  "$python_cpu" scripts/run_s19_s09_specialist_history.py --portfolio --arm "$arm"
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
  "$python_cpu" scripts/run_s19_s09_specialist_history.py --test-portfolio --arm "$arm"
done
