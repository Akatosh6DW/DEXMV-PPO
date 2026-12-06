#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
exec >>"$suite/S19/queue_shape_transfer_pilots.log" 2>&1
runner="$suite/S17/F01_registered/reproduction/python_cpu"
# Match the serial admission budget for this 3,300 MiB service and 3 GiB of desktop headroom.
reference_memory_kib=$(((3300 + 3072) * 1024))
status=0
for task in S05 S06; do
  for method in residual guided; do
    printf '%s START %s %s short PPO history\n' "$(date -Is)" "$task" "$method"
    if ! "$runner" scripts/run_s19_pad_history.py --task "$task" --method "$method" --minimum-memory-kib 5500000; then
      printf '%s INCOMPLETE %s %s short PPO history\n' "$(date -Is)" "$task" "$method"
      status=1
    fi
  done
done
for task in S05 S06; do
  printf '%s START %s earlier reference comparison\n' "$(date -Is)" "$task"
  if ! "$runner" scripts/run_s19_pad_physics.py --task "$task" --early-reference --published-protocol \
    --minimum-memory-kib "$reference_memory_kib"; then
    printf '%s INCOMPLETE %s earlier reference comparison\n' "$(date -Is)" "$task"
    status=1
  fi
done
for stage in pilot formal; do
  printf '%s START %s\n' "$(date -Is)" "$stage"
  if ! "$runner" scripts/run_s19_shape_studies.py --stage "$stage" --minimum-memory-kib 5200000; then
    printf '%s INCOMPLETE %s\n' "$(date -Is)" "$stage"
    status=1
  fi
done
exit "$status"
