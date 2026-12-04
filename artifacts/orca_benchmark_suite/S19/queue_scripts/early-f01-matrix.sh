#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_f01
exec >>"$out/queue_matrix.log" 2>&1
echo "$(date -Is) GPU F01 matrix waits for the native GPU check and CPU BC-start test"
for unit in f01-gpu-readiness early-f01-bc-start early-f01-demos; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done
grep -q PHYSICS_GPU_OK "$out/gpu_readiness.log"
while ! awk '/^MemAvailable:/ {exit ($2 < 5767168)}' /proc/meminfo; do sleep 20; done
echo "$(date -Is) Starting all fifteen F01 arms on CUDA"
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
exec /home/ll/miniconda3/envs/aero_rl/bin/python -u scripts/run_s19_f01_matrix.py --output "$out" --backend gpu
