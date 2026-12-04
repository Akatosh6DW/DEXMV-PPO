#!/usr/bin/env bash
set -euo pipefail
exec >>'artifacts/orca_benchmark_suite/S19/S14/queue_contact_v2_formal.log' 2>&1
status=0
for study in E24 E13 E14 E15 E16 E17 E18 E19 E20 E21 E22 E23; do
  echo "$(date -Is) $study waiting for sufficient memory before loading the simulator"
  until awk '/^MemAvailable:/ {exit ($2 < 5600000)}' /proc/meminfo; do sleep 15; done
  echo "$(date -Is) $study starts"
  if ! 'artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu' scripts/run_s19_s14_matrix.py --study "$study" --minimum-memory-kib 5600000; then
    echo "$(date -Is) $study exited before completion"
    status=1
  fi
done
exit "$status"
