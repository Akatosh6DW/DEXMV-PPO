set -euo pipefail
suite=artifacts/orca_benchmark_suite
out="$suite/S19/cube/S02_repeats"
exec >> "$out/queue_cube_matrix.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
reference="$suite/S19/cube/map_R1/recovery_reference.npz"
conditions=(B0_nominal B1_position B2_yaw B3_friction B4_mass B5_push)
steps=(0 40960 81920 122880)
status=0
wait_memory() {
  local minimum_kib=4400000
  printf '%s waiting for S02 physics (%s KiB available memory)\n' "$(date -Is)" "$minimum_kib"
  until awk -v minimum="$minimum_kib" '/^MemAvailable:/ {exit ($2 < minimum)}' /proc/meminfo; do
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
cpu_eval() {
  wait_memory
  "$python_cpu" scripts/evaluate_s19_cube.py --seed-start 40000 --count 200 --resume "$@"
}
calibrate() {
  local arm
  for arm in guided residual; do
    cpu_eval --run "$suite/S02/train/${arm}_s1001" --output "$out/s1001/replayed_archived_${arm}" --steps 163840 --archived-final --benchmarks B0_nominal B5_push || return
  done
}
train() {
  local seed="$1"; shift
  wait_memory
  "$python_cpu" scripts/run_s19_cube_matrix.py --suite S02 --seeds "$seed" --reference "$reference" --output "$out" --arms "$@" --workers 1 --retry-interrupted
}
endpoint() {
  local seed="$1" arm="$2" directory
  local evidence=()
  directory="$out/s$seed/heldout_$arm"
  if [[ ! -f "$directory/protocol.json" ]] || grep -q '"save_initial_states": true' "$directory/protocol.json"; then
    evidence=(--save-initial-states)
  fi
  cpu_eval --run "$out/s$seed/$arm" --output "$directory" --steps 163840 --benchmarks "${conditions[@]}" "${evidence[@]}"
}
nominal_curve() {
  local seed="$1" arm="$2"
  cpu_eval --run "$out/s$seed/$arm" --output "$out/s$seed/heldout_${arm}_nominal_curve_start" --steps "${steps[@]}" --benchmarks B0_nominal --save-initial-states
}
half_gain() {
  local seed="$1"
  cpu_eval --run "$out/s$seed/recovery_R1" --output "$out/s$seed/heldout_recovery_R1_half_gain" --steps 163840 --benchmarks B0_nominal --residual-gain .5
}
primary_seed() {
  local seed="$1"
  train "$seed" original recovery_R1 || return
  nominal_curve "$seed" recovery_R1 || return
  nominal_curve "$seed" original || return
  endpoint "$seed" recovery_R1 || return
  endpoint "$seed" original || return
  "$python_cpu" scripts/report_s19_s02.py --output "$out/cube_matrix.json"
}
reference_ablation() {
  cpu_eval --run "$out/s1001/recovery_R1" --output "$out/s1001/heldout_R1_zero_correction" --steps 0 --benchmarks "${conditions[@]}" --residual-gain 0
}
friction_selection() {
  local arm
  for arm in nominal recovery; do
    "$python_cpu" scripts/replay_s19_s02_friction_selection.py --arm "$arm" || return
  done
  "$python_cpu" scripts/replay_s19_s02_friction_selection.py --progress
}
supplement() {
  local seed="$1" arm
  train "$seed" pure guided linear unrefined || return
  for arm in pure guided linear unrefined; do endpoint "$seed" "$arm" || return; done
  "$python_cpu" scripts/report_s19_s02.py --output "$out/cube_matrix.json"
}
group S02_seed_1002_paired_primary primary_seed 1002
group archived_cpu_calibration calibrate
group reference_zero_correction reference_ablation
group reference_friction_selection friction_selection
for seed in {1001..1010}; do
  if (( seed > 1002 )); then group "S02_seed_${seed}_paired_primary" primary_seed "$seed"; fi
  group "S02_seed_${seed}_half_gain" half_gain "$seed"
  group "S02_seed_${seed}_other_controls" supplement "$seed"
  for arm in original recovery_R1 pure guided linear unrefined; do
    group "S02_seed_${seed}_${arm}_nominal_curve" nominal_curve "$seed" "$arm"
  done
done
"$python_cpu" scripts/report_s19_s02.py --output "$out/cube_matrix.json"
exit "$status"
