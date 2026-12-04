#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/S09/feedback_teacher"
exec >>"$out/queue_expert_ppo.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
producer=dexmv-s19-s09-feedback-teacher.service

for arm in original recovery; do
  binding="$out/$arm/B15_feedback_recovery_experts/data_binding.json"
  printf '%s WAIT feedback experts for %s\n' "$(date -Is)" "$arm"
  until [[ -s "$binding" ]]; do
    if ! systemctl --user is-active --quiet "$producer"; then
      printf 'Missing feedback BC experts %s\n' "$binding"
      exit 1
    fi
    sleep 30
  done
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
  "$python_cpu" scripts/run_s19_s09_specialist_history.py --arm "$arm" --job E102_feedback_expert_ppo
  while ! awk '/^MemAvailable:/ {exit ($2 < 5505024)}' /proc/meminfo; do sleep 20; done
  "$python_cpu" scripts/run_s19_s09_learned_residual_history.py --arm "$arm" --job E103_feedback_bc_residual
  "$python_cpu" scripts/run_s19_s09_feedback_data.py --report-ppo
done
