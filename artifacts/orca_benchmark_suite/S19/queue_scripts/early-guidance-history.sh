#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_guidance
exec >>"$out/queue_history.log" 2>&1
echo "$(date -Is) Waiting for F01 and the completed retarget labels on the GPU queue"
for unit in early-f01-matrix early-guidance-labels; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done
while ! awk '/^MemAvailable:/ {exit ($2 < 5767168)}' /proc/meminfo; do sleep 20; done
echo "$(date -Is) Start P01, C01, and L01 with matched GPU PPO controls"
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
exec /home/ll/miniconda3/envs/aero_rl/bin/python -u \
  scripts/run_s19_guidance_history.py --fit "$out/fit" --output "$out" --backend gpu
