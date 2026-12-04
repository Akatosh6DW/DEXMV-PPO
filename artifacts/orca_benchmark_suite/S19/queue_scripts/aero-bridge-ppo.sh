#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/aero
exec >>"$out/queue_bridge_ppo.log" 2>&1
echo "$(date -Is) Waiting for the corrected Aero retarget job"
while systemctl --user is-active --quiet dexmv-s19-aero-retarget.service; do sleep 20; done
logs=Aero-Hand/sim_rl/mujoco_playground/logs
base=AeroCubeGraspV2ForceCapsuleBottlePalmQbrResidualPrior
run_case() {
  local route="$1" archive="$2"
  test -f "$out/${route}_retarget/fit/fit.json"
  echo "$(date -Is) WAIT MEMORY $route PPO comparison"
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 15; done
  echo "$(date -Is) START $route PPO comparison"
  bash scripts/run_s19_aero_bridge_ppo.sh "$archive" "$out/${route}_retarget/fit" "$out/${route}_bridge_comparison"
}
run_case direct "$logs/${base}AeroDirect-20260513-113608-dexmv_aero_direct_residual_smoke"
run_case bridge "$logs/$base-20260513-032718-dexmv_residual_smoke"
