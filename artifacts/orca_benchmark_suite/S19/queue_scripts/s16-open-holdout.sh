#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19
exec >>"$out/queue_s16_open_holdout.log" 2>&1
python_cpu=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
reporter=scripts/report_s19_s16_curriculum_progress.py
minimum_memory="${S19_S16_REPLAY_MIN_KIB:-4194304}"
export JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest JAX_PMAP_SHMAP_MERGE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -n ${S19_S16_REPLAY_AFTER_UNIT:-} ]]; then
  printf '%s waiting for %s before resuming S16 replay\n' "$(date -Is)" "$S19_S16_REPLAY_AFTER_UNIT"
  while systemctl --user is-active --quiet "$S19_S16_REPLAY_AFTER_UNIT"; do sleep 15; done
fi

evaluate() {
  printf '%s waiting for S16 replay memory %s\n' "$(date -Is)" "$*"
  while ! awk -v minimum="$minimum_memory" '/^MemAvailable:/ {exit ($2 < minimum)}' /proc/meminfo ||
        ! awk '/^full / {split($2, pressure, "="); exit (pressure[2] >= 0.5)}' /proc/pressure/memory; do sleep 15; done
  printf '%s START %s\n' "$(date -Is)" "$*"
  "$python_cpu" scripts/replay_s19_s16_holdout.py "$@"
}

read_plan() {
  "$python_cpu" "$reporter" "$@" | awk '
    /^Failed to import (warp|mujoco_warp): / { print > "/dev/stderr"; next }
    { print }
  '
}

plan=$(read_plan --print-missing-replay-plan)
pending=()
if [[ -n "$plan" ]]; then mapfile -t pending <<< "$plan"; fi
status=0
while ((${#pending[@]})); do
  waiting=()
  for job in "${pending[@]}"; do
    IFS=$'\t' read -r arm series stage summary <<< "$job"
    if [[ -s "$summary" ]]; then
      checkpoints=$(read_plan --print-checkpoint-plan "$arm" "$series" "$stage")
      while IFS=$'\t' read -r condition budget_line; do
        [[ -n "$condition" ]] || continue
        read -ra budgets <<< "$budget_line"
        if evaluate --arm "$arm" --series "$series" --stage "$stage" --conditions "$condition" --steps "${budgets[@]}"; then
          "$python_cpu" "$reporter"
        else
          printf '%s FAILED replay %s %s stage %s %s\n' "$(date -Is)" "$arm" "$series" "$stage" "$condition"
          status=1
        fi
      done <<< "$checkpoints"
      continue
    fi
    producer=dexmv-s19-disturbance-curriculum.service
    if [[ "$series" == approach-wide ]]; then producer=dexmv-s19-s16-push-wide.service; fi
    if [[ "$arm" != historical ]] && systemctl --user is-active --quiet "$producer"; then
      waiting+=("$job")
    else
      printf '%s MISSING training checkpoint %s\n' "$(date -Is)" "$summary"
      status=1
    fi
  done
  pending=("${waiting[@]}")
  if ((${#pending[@]})); then sleep 30; fi
done
"$python_cpu" "$reporter"
remaining=$(read_plan --print-missing-replay-plan)
if [[ -n "$remaining" ]]; then
  printf '%s INCOMPLETE verified replay stages:\n%s\n' "$(date -Is)" "$remaining"
  status=1
fi
exit "$status"
