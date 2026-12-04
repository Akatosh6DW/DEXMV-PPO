#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/S09/learned_residual_history"
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
runner=scripts/run_s19_s09_learned_residual_history.py

printf '%s waiting for reconstructed original and R1 portfolios\n' "$(date -Is)"
while systemctl --user is-active --quiet dexmv-s19-s09-specialist-history.service; do sleep 30; done
"$python_cpu" "$runner" --audit
job_list=$("$python_cpu" "$runner" --list-jobs)
if [[ -z "$job_list" ]]; then exit 1; fi
mapfile -t jobs <<<"$job_list"
for job in "${jobs[@]}"; do
  for arm in original recovery; do
    while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
    printf '%s START %s %s\n' "$(date -Is)" "$job" "$arm"
    "$python_cpu" "$runner" --job "$job" --arm "$arm"
  done
done
