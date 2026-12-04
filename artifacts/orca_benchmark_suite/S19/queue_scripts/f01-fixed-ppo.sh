#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_f01
exec >>"$out/queue_fixed_ppo.log" 2>&1
printf '%s F01 three-arm CPU replay on the registered test resets\n' "$(date -Is)"
while ! awk '/^MemAvailable:/ {exit ($2 < 4194304)}' /proc/meminfo; do sleep 15; done
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
cpu=$(awk '/Cpus_allowed_list/ {split($2, a, /[-,]/); print a[1]}' /proc/self/status)
exec taskset -c "$cpu" artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu \
  scripts/evaluate_s19_f01_matched_steps.py --matrix "$out/matrix" \
  --output "$out/same_budget_s0_all" --include-scratch --reuse-two-arm "$out/same_budget_s0"
