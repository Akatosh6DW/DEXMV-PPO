#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_f01
exec >>"$out/queue_same_budget.log" 2>&1
while [[ ! -f "$out/matrix/bc_seed0/training_summary.json" ]]; do
  systemctl --user is-active --quiet dexmv-s19-early-f01-matrix.service
  sleep 15
done
echo "$(date -Is) Six fixed points on the original 32 F01 test resets"
while ! awk '/^MemAvailable:/ {exit ($2 < 4194304)}' /proc/meminfo; do sleep 10; done
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
cpu=$(awk '/Cpus_allowed_list/ {split($2, a, /[-,]/); print a[1]}' /proc/self/status)
exec taskset -c "$cpu" artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu \
  scripts/evaluate_s19_f01_matched_steps.py --matrix "$out/matrix" --output "$out/same_budget_s0"
