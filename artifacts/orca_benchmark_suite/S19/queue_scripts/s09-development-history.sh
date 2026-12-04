#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19"
scripts="$out/queue_scripts"
exec >>"$out/S09/queue_development_history.log" 2>&1

for family in phase-bc optimizer-history specialist-history feedback-teacher feedback-expert-ppo learned-residual-history; do
  printf '%s S09 %s waiting for available memory\n' "$(date -Is)" "$family"
  until awk '/^MemAvailable:/ {exit ($2 < 5000000)}' /proc/meminfo; do sleep 20; done
  printf '%s START S09 %s\n' "$(date -Is)" "$family"
  bash "$scripts/s09-$family.sh"
  printf '%s DONE S09 %s\n' "$(date -Is)" "$family"
done
