#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/S09/feedback_teacher"
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
runner=scripts/run_s19_s09_feedback_teacher.py
producer=dexmv-s19-s09-phase-bc.service

"$python_cpu" "$runner"
for arm in original recovery; do
  binding="$suite/S19/S09/phase_bc/$arm/s13102/bc/s19_protocol.json"
  printf '%s WAIT teacher source for %s\n' "$(date -Is)" "$arm"
  until [[ -s "$binding" ]]; do
    if ! systemctl --user is-active --quiet "$producer"; then
      printf 'Missing phase BC source %s\n' "$binding"
      exit 1
    fi
    sleep 30
  done
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
  printf '%s START %s feedback teacher\n' "$(date -Is)" "$arm"
  "$python_cpu" "$runner" --arm "$arm"
done
