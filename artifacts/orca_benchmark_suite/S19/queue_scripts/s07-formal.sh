#!/usr/bin/env bash
set -euo pipefail
exec >>artifacts/orca_benchmark_suite/S19/S07/queue_formal.log 2>&1
echo "$(date -Is) S07 starts"
exec 'artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu' scripts/run_s19_s07.py --minimum-memory-kib 4800000
