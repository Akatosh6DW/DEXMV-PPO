#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
exec >>"$suite/S19/queue_cylinder_matrix.log" 2>&1
runner="$suite/S17/F01_registered/reproduction/python_cpu"
status=0
for study in cylinder_s02 cylinder_raw; do
  printf '%s START %s\n' "$(date -Is)" "$study"
  if ! "$runner" scripts/run_s19_cylinder_matrix.py --study "$study" --minimum-memory-kib 5000000; then
    printf '%s INCOMPLETE %s\n' "$(date -Is)" "$study"
    status=1
  fi
done
exit "$status"
