#!/usr/bin/env bash
set -euo pipefail
exec >>artifacts/orca_benchmark_suite/S19/queue_pose_formal.log 2>&1
pending=0
for study in S09 S10; do
  echo "$(date -Is) $study starts"
  if ! 'artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu' scripts/run_s19_pose_matrix.py --task "$study" --minimum-memory-kib 5000000; then
    echo "$(date -Is) $study exited before completion"
    pending=1
  fi
done
exit "$pending"
