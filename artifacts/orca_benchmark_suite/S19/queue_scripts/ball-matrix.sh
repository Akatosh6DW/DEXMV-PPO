set -euo pipefail
suite=artifacts/orca_benchmark_suite
out="$suite/S19/ball/S17_repeats"
exec >> "$out/queue_ball_matrix.log" 2>&1
runner="$suite/S17/F01_registered/reproduction/python_cpu"
fit="$suite/S19/ball/S17_map_R1/fit.json"
mapping_aliases=$("$runner" scripts/run_s19_ball_matrix.py --fit "$fit" --output "$out" --audit-mappings)
status=0
wait_memory() {
  local minimum_kib="${1:-5700000}"
  local swap_minimum_kib="${DEXMV_S19_MIN_SWAP_FREE_KIB:-1048576}"
  printf '%s waiting for S17 physics (%s KiB available memory)\n' "$(date -Is)" "$minimum_kib"
  until awk -v minimum="$minimum_kib" -v swap_minimum="$swap_minimum_kib" '/^MemAvailable:/ {mem=$2} /^SwapFree:/ {swap=$2}
        END {exit (mem < minimum || swap < swap_minimum)}' /proc/meminfo &&
        awk '/^full / {split($2, value, "="); exit (value[2] >= 0.5)}' /proc/pressure/memory; do
    sleep 15
  done
}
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
ordinary() {
  local material="$1" repeat="$2" arm="$3" stage name
  local steps=()
  if [[ "$material" == soft && "$arm" == recovery && "$repeat" != 0 ]]; then
    while systemctl --user is-active --quiet dexmv-s19-soft-r1-repeats.service; do sleep 20; done
  fi
  wait_memory
  "$runner" scripts/run_s19_ball_matrix.py --fit "$fit" --output "$out" --repeats "$repeat" --materials "$material" --modes "$arm" --only "$arm" --workers 2 --eval-workers 1 --retry-interrupted || return
  for stage in base adapt; do
    name="${arm}_s${repeat}_$stage"
    if [[ "$stage" == base ]]; then
      steps=(0 10240 20480 40960 81920 163840)
    elif [[ "$arm" == recovery && "$repeat" == 0 ]]; then
      # Both first-seed panels already include a committed 10,240-step replay.
      steps=(0 10240 20480 40960 61440)
    else
      steps=(0 20480 40960 61440)
    fi
    if [[ ! -s "$out/$material/heldout_$name/complete.json" ]]; then wait_memory 4650000; fi
    "$runner" scripts/evaluate_s19_ball.py --run "$out/$material/$name" --output "$out/$material/heldout_$name" --steps "${steps[@]}" --conditions nominal single compound --workers 2 --resume || return
    if [[ ! -f "$out/$material/paired_$name.json" ]]; then
      "$runner" scripts/report_s19_ball.py --run "$out/$material/$name" --evaluation "$out/$material/heldout_$name" --repeat "$repeat" --output "$out/$material/paired_$name.json" || return
    fi
  done
}
curriculum() {
  local material="$1" repeat="$2" series="$3" arm phase name
  local missing=0
  for arm in original recovery; do
    for phase in 0 1 2; do
      name="${arm}_${series}_s${repeat}_p$phase"
      if [[ ! -s "$out/$material/$name/summary.json" ]]; then missing=1; fi
    done
  done
  if (( missing )); then wait_memory; fi
  "$runner" scripts/run_s19_ball_matrix.py --fit "$fit" --output "$out" --repeats "$repeat" --materials "$material" --stage "$series" --course-maps original recovery --only original recovery --workers 2 --eval-workers 1 --retry-interrupted || return
  for phase in 0 1 2; do
    for arm in original recovery; do
      name="${arm}_${series}_s${repeat}_p$phase"
      if [[ ! -s "$out/$material/heldout_$name/complete.json" ]]; then wait_memory 4650000; fi
      "$runner" scripts/evaluate_s19_ball.py --run "$out/$material/$name" --output "$out/$material/heldout_$name" --steps 0 10240 20480 --conditions nominal --workers 2 --resume || return
    done
  done
  "$runner" scripts/report_s19_ball_curriculum.py --root "$out" --output "$out/curriculum.json"
}
for material in rigid soft; do
  for series in course matched; do group "${material}_${series}_s0" curriculum "$material" 0 "$series"; done
done
for arm in recovery nominal; do
  for repeat in 0 1 2; do
    for material in soft rigid; do
      if [[ "$arm" == nominal && " $mapping_aliases " == *" $material "* ]]; then
        printf '%s REUSE %s nominal s%s from recovery\n' "$(date -Is)" "$material" "$repeat"
        continue
      fi
      group "${material}_${arm}_s$repeat" ordinary "$material" "$repeat" "$arm"
    done
  done
done
group S17_cross_seed "$runner" scripts/report_s19_ball_cross_seed.py "$out" --fit "$fit"
for repeat in 1 2; do
  for material in soft rigid; do
    for series in course matched; do group "${material}_${series}_s$repeat" curriculum "$material" "$repeat" "$series"; done
  done
done
while systemctl --user is-active --quiet dexmv-s19-s17-friction-first.service; do sleep 20; done
wait_memory
group effective_friction "$runner" scripts/evaluate_s19_ball_effective_friction.py \
  --fit "$fit" --runs "$out" --output "$out/effective_friction" --workers 2
wait_memory
group S17_early_ablations "$runner" scripts/run_s19_ball_development.py --fit "$fit" --ablations --minimum-memory-kib 5700000
wait_memory
group S17_reference_pilots "$runner" scripts/replay_s19_ball_pilots.py --fit "$fit" --minimum-memory-kib 5700000
wait_memory
group S17_diameter "$runner" scripts/replay_s19_ball_diameters.py --fit "$fit" --minimum-memory-kib 5700000
wait_memory
group S17_legacy "$runner" scripts/run_s19_ball_development.py --fit "$fit" --minimum-memory-kib 5700000
wait_memory
group S17_R01 "$runner" scripts/run_s19_ball_r01.py --fit "$fit" --minimum-memory-kib 5700000
exit "$status"
