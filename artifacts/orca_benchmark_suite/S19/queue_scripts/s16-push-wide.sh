#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19"
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
producer=dexmv-s19-disturbance-curriculum.service
exec >>"$out/queue_s16_push_and_wide_approach.log" 2>&1
exec 9>"$out/.s16-push-and-wide.lock"
flock 9

wait_for_output() {
  local path="$1"
  while [[ ! -s "$path" ]] && systemctl --user is-active --quiet "$producer"; do
    sleep 30
  done
}

wait_memory() {
  local minimum_kib=5505024
  until awk -v minimum="$minimum_kib" '/^MemAvailable:/ {exit ($2 < minimum)}' /proc/meminfo; do
    sleep 15
  done
}

status=0
for arm in recovery ppo residual; do
  run_root="$out/S15/S16_repeats"
  if [[ "$arm" != ppo ]]; then run_root="$run_root/$arm"; fi
  printf '%s waiting for wide-approach %s and its near parent\n' "$(date -Is)" "$arm"
  wait_for_output "$run_root/S16_C02_near_s170101/summary.json"
  wait_memory
  if ! "$python_cpu" scripts/run_s19_s16_curriculum.py --arm "$arm" --series approach-wide; then
    printf '%s INCOMPLETE wide-approach %s\n' "$(date -Is)" "$arm"
    status=1
  fi
done

printf '%s waiting for the registered R1 parent to replay random and compound pushes\n' "$(date -Is)"
wait_for_output "$out/S15/repeats/r1/recovery/adapt/summary.json"
wait_memory
if ! "$python_cpu" scripts/run_s19_s16_push.py; then status=1; fi
exit "$status"
