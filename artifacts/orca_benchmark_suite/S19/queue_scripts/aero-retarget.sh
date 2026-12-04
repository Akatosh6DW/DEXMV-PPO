#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/aero
exec >>"$out/queue_retarget.log" 2>&1
py=/home/ll/miniconda3/envs/aero_rl/bin/python
logs=Aero-Hand/sim_rl/mujoco_playground/logs
base=AeroCubeGraspV2ForceCapsuleBottlePalmQbrResidualPrior
direct="${base}AeroDirect"
direct_archive="$logs/$direct-20260513-113608-dexmv_aero_direct_residual_smoke"
bridge_archive="$logs/$base-20260513-032718-dexmv_residual_smoke"
test -r "$direct_archive/checkpoints/config.json"
test -r "$bridge_archive/checkpoints/config.json"

export JAX_PLATFORMS=cpu
echo "$(date -Is) Exact Aero paths verified. Waiting for the label prerequisites"
for unit in paused-fits early-guidance-labels; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done

label() {
  while ! awk '/^MemAvailable:/ {exit ($2 < 5242880)}' /proc/meminfo; do sleep 15; done
  "$py" scripts/label_s19_aero_retarget.py "$@"
}

collect() {
  local route="$1" env_name="$2" archive="$3" prior="$4"
  local dest="$out/${route}_retarget" config="$archive/checkpoints/config.json"
  echo "$(date -Is) START $route"
  test -f "$dest/smoke/complete.json"
  label --environment "$env_name" --config "$config" \
    --prior "$prior" --output "$dest/train" --resume --seeds 69020 69021 69022 69023 69024 69025 69026 69027
  label --environment "$env_name" --config "$config" \
    --prior "$prior" --output "$dest/validation" --resume --seeds 69120 69121 69122 69123
  if [[ ! -f "$dest/fit/fit.json" ]]; then
    "$py" scripts/fit_s19_aero_retarget.py --train "$dest/train" --valid "$dest/validation" \
      --config "$config" --prior "$prior" --output "$dest/fit"
  fi
  echo "$(date -Is) DONE $route"
}
collect direct "$direct" "$direct_archive" artifacts/ppo_bridge/demo_dataset_aero_direct.npz
collect bridge "$base" "$bridge_archive" artifacts/ppo_bridge/demo_dataset.npz

echo "$(date -Is) Label fits ready. Waiting for the shape replay before handing over to PPO"
while systemctl --user is-active --quiet dexmv-s19-shape-orientation.service; do sleep 20; done
