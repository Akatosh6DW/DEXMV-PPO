#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_residual_history
fit=artifacts/orca_benchmark_suite/S19/early_guidance/fit
exec >>"$out/queue_history.log" 2>&1
echo "$(date -Is) Waiting for the earlier GPU PPO batches and native R10 prior replay"
for unit in early-f01-matrix early-guidance-history early-residual-priors; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done
while ! awk '/^MemAvailable:/ {exit ($2 < 7340032)}' /proc/meminfo; do sleep 20; done
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
exec /home/ll/miniconda3/envs/aero_rl/bin/python -u \
  scripts/run_s19_residual_history.py --fit "$fit" --output "$out" --backend gpu \
  --minimum-memory-kib 7340032
