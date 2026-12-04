#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19"
runner="$suite/S17/F01_registered/reproduction/python_cpu"
first=dexmv-s19-s03-panels.service
producer=dexmv-s19-s04-resume.service
replay_minimum=${DEXMV_S19_S03_REPLAY_MINIMUM_KIB:-5200000}
exec >>"$out/queue_s03_remaining_panels.log" 2>&1

printf '%s waiting for the first two S03 seeds\n' "$(date -Is)"
while systemctl --user is-active --quiet "$first"; do sleep 30; done

native_stage=
case ${DEXMV_S19_S03_NATIVE_ONLY:-0} in
  1) native_stage=native-panels ;;
  isolated) native_stage=native-isolated ;;
esac
if [[ -n "$native_stage" ]]; then
  exec "$runner" scripts/run_s19_early_cube.py --stage "$native_stage" --seeds {21003..21010} \
    --minimum-memory-kib "$replay_minimum"
fi

ready() {
  local root="$out/cube/s$1" arm
  for arm in pure guided original recovery_R1; do
    [[ -s "$root/$arm/summary.json" ]] || return 1
  done
}

status=0
for stage in force training; do
  options=()
  if [[ "$stage" == force ]]; then options=(--force-only); fi
  printf '%s START S03 development %s\n' "$(date -Is)" "$stage"
  if ! "$runner" scripts/run_s19_s03_development.py "${options[@]}" --minimum-memory-kib 5200000; then
    printf '%s INCOMPLETE S03 development %s\n' "$(date -Is)" "$stage"
    status=1
  fi
done
for arm in pure guided original recovery_R1 bc; do
  for condition in B0_nominal B1_position B2_yaw B3_friction B4_mass B5_push X_cuboid X_sphere; do
    printf '%s CHECK S03 compiled evaluator %s %s\n' "$(date -Is)" "$arm" "$condition"
    if ! "$runner" scripts/verify_s19_s03_reused_compilation.py --arm "$arm" --condition "$condition" \
        --minimum-memory-kib "$replay_minimum"; then
      printf '%s S03 keeping prior evaluator for %s %s\n' "$(date -Is)" "$arm" "$condition"
    fi
  done
done
for seed in {21003..21010}; do
  while ! ready "$seed" && systemctl --user is-active --quiet "$producer"; do sleep 30; done
  if ! ready "$seed"; then
    printf '%s INCOMPLETE S03 seed %s has missing weights\n' "$(date -Is)" "$seed"
    status=1
    continue
  fi
  if ! "$runner" scripts/run_s19_early_cube.py --stage panels --seeds "$seed" --minimum-memory-kib "$replay_minimum"; then
    status=1
  fi
done
exit "$status"
