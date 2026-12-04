#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_guidance
exec >>"$out/queue_c01_common_reward.log" 2>&1
result="$out/C01/seed12_common_reward.json"
if [[ -s "$result" ]]; then exit 0; fi
printf '%s WAIT GPU queue for C01 common evaluation\n' "$(date -Is)"
while systemctl --user is-active --quiet dexmv-s19-early-guidance-history.service; do sleep 30; done
printf '%s WAIT MEMORY for C01 common evaluation\n' "$(date -Is)"
while ! awk '/^MemAvailable:/ {exit ($2 < 5242880)}' /proc/meminfo ||
      ! awk '/^full / {split($2,a,"="); exit (a[2] >= 1)}' /proc/pressure/memory; do sleep 15; done
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
printf '%s START C01 common evaluation seed 12\n' "$(date -Is)"
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:2])))')
taskset -c "$cpus" /home/ll/miniconda3/envs/aero_rl/bin/python -u scripts/evaluate_s19_reward_pair.py \
  "$out" --seed 12 --output "$result" --batch-size 1
printf '%s DONE C01 common evaluation seed 12\n' "$(date -Is)"
