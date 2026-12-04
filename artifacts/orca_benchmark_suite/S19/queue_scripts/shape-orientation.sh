set -euo pipefail
suite=artifacts/orca_benchmark_suite
out="$suite/S19"
log="$out/queue_shape_orientation.log"
exec >> "$log" 2>&1
printf '%s waiting for earlier S19 physics batches\n' "$(date --iso-8601=seconds)"
for unit in resume-serial paused-fits; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
steps=(0 40960 81920 122880 163840)
s03="$out/cube/s21001"
s09_original="$out/S09/original_s9101"
if [[ ! -f "$s09_original/step_000163840/params.pkl" ]]; then
  s09_original="$suite/S09/train/residual_s9101"
fi
s09() {
  local suffix="$1"; shift
  "$python_cpu" scripts/evaluate_s19_pose.py --task S09 --output "$out/S09/heldout_curves" --steps "${steps[@]}" --strata "$@" --run "$out/S09/recovery_s9101" "$s09_original" "$suite/S09/train/ppo_s9101" "$suite/S09/train/guided_s9101" || return
  if [[ ! -f "$out/S09/paired_${suffix}_s9101.json" ]]; then
    "$python_cpu" scripts/report_s19_pose.py --task S09 --evaluation "$out/S09/heldout_curves" --mapped recovery_s9101 --controls "${s09_original##*/}" ppo_s9101 guided_s9101 --strata "$@" --output "$out/S09/paired_${suffix}_s9101.json" || return
  fi
}
s10() {
  "$python_cpu" scripts/evaluate_s19_pose.py --task S10 --output "$out/S10/heldout_curves" --steps "${steps[@]}" --strata aligned --run "$out/S10/recovery_R1" "$suite/S10/train/residual_s22101" "$suite/S10/train/ppo_s22101" "$suite/S10/train/guided_s22101" || return
  if [[ ! -f "$out/S10/paired_aligned_s22101.json" ]]; then
    "$python_cpu" scripts/report_s19_pose.py --task S10 --evaluation "$out/S10/heldout_curves" --mapped recovery_R1 --controls residual_s22101 ppo_s22101 guided_s22101 --strata aligned --output "$out/S10/paired_aligned_s22101.json" || return
  fi
}
transfer() {
  local horizon="$1"; shift
  "$python_cpu" scripts/replay_s19_s03_tests.py --run "$s03/recovery_R1" --output "$s03/s03_recovery_transfer" --budget "$horizon" --condition "$@" --batch 20 || return
  "$python_cpu" scripts/replay_s19_s03_tests.py --run "$s03/original" --output "$s03/s03_original_transfer" --budget "$horizon" --condition "$@" --batch 20 || return
}
status=0
group() {
  local name="$1"; shift
  if awk -v name="$name" '$2 == "DONE" && $3 == name {done_group = 1} END {exit !done_group}' "$log"; then
    printf '%s ALREADY DONE %s\n' "$(date --iso-8601=seconds)" "$name"
    return
  fi
  printf '%s WAIT MEMORY %s\n' "$(date --iso-8601=seconds)" "$name"
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 15; done
  printf '%s START %s\n' "$(date --iso-8601=seconds)" "$name"
  if "$@"; then
    printf '%s DONE %s\n' "$(date --iso-8601=seconds)" "$name"
  else
    printf '%s FAILED %s\n' "$(date --iso-8601=seconds)" "$name"
    status=1
  fi
}
while systemctl --user is-active --quiet dexmv-s19-s03-first-transfer.service; do sleep 10; done
group S03_shape_163840 transfer 163840 X_cuboid X_sphere
group S10_aligned s10
group S09_uniform s09 uniform uniform
group S09_direction_strata s09 directional web x y z
group S03_shape_and_feedback_655360 transfer 655360 X_cuboid X_sphere mechanism
exit "$status"
