set -euo pipefail
suite=artifacts/orca_benchmark_suite
out="$suite/S19"
exec >> "$out/queue_disturbance_curriculum.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
fit="$out/S14/map_R1/fit.json"
status=0
group() {
  local id="$1"; shift
  printf '%s START %s\n' "$(date --iso-8601=seconds)" "$id"
  if "$@"; then
    printf '%s DONE %s\n' "$(date --iso-8601=seconds)" "$id"
  else
    printf '%s FAILED %s\n' "$(date --iso-8601=seconds)" "$id"
    status=1
  fi
}
if [[ ! -f "$fit" ]]; then
  printf 'S14 contact-v2 mapping fit is missing at %s\n' "$fit"
  exit 1
fi
wait_memory() {
  local swap_minimum_kib="${DEXMV_S19_MIN_SWAP_FREE_KIB:-1048576}"
  while ! awk -v swap_minimum="$swap_minimum_kib" '/^MemAvailable:/ {mem=$2} /^SwapFree:/ {swap=$2}
         END {exit (mem < 5505024 || swap < swap_minimum)}' /proc/meminfo ||
        ! awk '/^full / {split($2, pressure, "="); exit (pressure[2] >= 0.5)}' /proc/pressure/memory; do
    printf '%s waiting for S15/S16 available memory and swap\n' "$(date -Is)"
    sleep 60
  done
}
wait_memory
group S16_R1_same_budget "$python_cpu" scripts/run_s19_s16_curriculum.py --arm recovery --fit "$fit"
for arm in ppo residual; do
  wait_memory
  group "S16_control_${arm}" "$python_cpu" scripts/run_s19_s16_curriculum.py --arm "$arm"
done
printf '%s waiting for current S19 physics batches\n' "$(date --iso-8601=seconds)"
while systemctl --user is-active --quiet dexmv-s19-resume-serial.service || systemctl --user is-active --quiet dexmv-s19-paused-fits.service || systemctl --user is-active --quiet dexmv-s19-aero-retarget.service || systemctl --user is-active --quiet dexmv-s19-aero-bridge-ppo.service || systemctl --user is-active --quiet dexmv-s19-shape-orientation.service || systemctl --user is-active --quiet dexmv-s19-pad-checkpoints.service; do sleep 20; done
for repeat in 1 2 3; do
  for arm in recovery nominal residual guided ppo; do
    wait_memory
    group "S15_train_${arm}_r${repeat}" "$python_cpu" scripts/run_s19_s15_matrix.py --fit "$fit" --repeat "$repeat" --method "$arm"
  done
done
group S15_freeze_all "$python_cpu" scripts/evaluate_s19_s15.py --fit "$fit" --freeze-comparison
if [[ ! -f "$out/S15/comparison_protocol.json" ]]; then exit 1; fi
for repeat in 1 2 3; do
  for arm in recovery nominal residual guided ppo; do
    wait_memory
    group "S15_test_${arm}_r${repeat}" "$python_cpu" scripts/evaluate_s19_s15.py --fit "$fit" --repeat "$repeat" --arm "$arm" --workers 1
  done
done
group S15_compare "$python_cpu" scripts/report_s19_s15.py
exit "$status"
