#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_residual_history
fit=artifacts/orca_benchmark_suite/S19/early_guidance/fit
exec >>"$out/queue_priors.log" 2>&1
echo "$(date -Is) Waiting for complete E01 and available memory"
while systemctl --user is-active --quiet dexmv-s19-early-e01-prior.service; do sleep 15; done
while ! awk '/^MemAvailable:/ {exit ($2 < 5767168)}' /proc/meminfo; do sleep 20; done
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
py=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
cpu=$(awk '/Cpus_allowed_list/ {split($2, a, /[-,]/); print a[1]}' /proc/self/status)
if [[ ! -f "$out/trainer_smoke_prior/summary.json" ]]; then
  taskset -c "$cpu" "$py" scripts/s19_residual_history_entry.py --arm=residual --shape=cube \
    --steps=0 --evals=3 --eval-start=100 --eval-count=1 --reference="$fit/recovery_reference.npz" \
    --output="$out/trainer_smoke_prior" --zero
fi
echo "$(date -Is) Starting original R10 32-state prior evaluation on three geometries"
exec taskset -c "$cpu" "$py" scripts/evaluate_s19_residual_history.py --panel R10_priors --fit "$fit" --output "$out"
