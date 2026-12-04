#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/aero
exec >>"$out/queue_direct_full.log" 2>&1
export JAX_PLATFORMS=cpu
for unit in aero-retarget aero-d02-archive; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done
echo "$(date -Is) Starting Aero Direct D01, D02, D03b, D04, and D05"
runner=/home/ll/miniconda3/envs/aero_rl/bin/python
"$runner" -u scripts/run_s19_aero_matrix.py \
  --direct-long --fit "$out/direct_retarget/fit" --output "$out/direct_long_comparison" --minimum-memory-kib 5800000
exec "$runner" -u scripts/report_s19_aero_progress.py
