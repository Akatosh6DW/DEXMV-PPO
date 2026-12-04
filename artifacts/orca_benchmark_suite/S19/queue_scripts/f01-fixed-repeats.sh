#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_f01
exec >>"$out/queue_fixed_repeats.log" 2>&1
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
cpu=$(awk '/Cpus_allowed_list/ {split($2, a, /[-,]/); print a[1]}' /proc/self/status)
python_cpu=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
while systemctl --user is-active --quiet dexmv-s19-f01-fixed-ppo.service; do sleep 15; done
for seed in 1 2 3 4; do
  printf '%s waiting for F01 seed %s checkpoints\n' "$(date -Is)" "$seed"
  while [[ ! -f "$out/matrix/scratch_seed$seed/training_summary.json" ]]; do
    if ! systemctl --user is-active --quiet dexmv-s19-early-f01-matrix.service; then
      printf '%s GPU matrix exited before completing seed %s\n' "$(date -Is)" "$seed" >&2
      exit 1
    fi
    sleep 20
  done
  while ! awk '/^MemAvailable:/ {exit ($2 < 4194304)}' /proc/meminfo; do sleep 15; done
  printf '%s replaying F01 seed %s\n' "$(date -Is)" "$seed"
  taskset -c "$cpu" "$python_cpu" scripts/evaluate_s19_f01_matched_steps.py \
    --matrix "$out/matrix" --output "$out/same_budget_s${seed}_all" --train-seed "$seed" --include-scratch
done
