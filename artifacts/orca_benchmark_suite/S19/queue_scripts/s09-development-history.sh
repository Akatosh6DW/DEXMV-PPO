#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19"
scripts="$out/queue_scripts"
exec >>"$out/S09/queue_development_history.log" 2>&1

status=0
for family in phase-bc optimizer-history specialist-history feedback-teacher feedback-expert-ppo learned-residual-history; do
  printf '%s S09 %s waiting for available memory\n' "$(date -Is)" "$family"
  until awk '/^MemAvailable:/ {exit ($2 < 5000000)}' /proc/meminfo; do sleep 20; done
  printf '%s START S09 %s\n' "$(date -Is)" "$family"
  if bash "$scripts/s09-$family.sh"; then
    printf '%s DONE S09 %s\n' "$(date -Is)" "$family"
  else
    status=1
    printf '%s INCOMPLETE S09 %s\n' "$(date -Is)" "$family"
    # The original audit requires every historical job. This release retains four
    # independently checkable optimizer recipes even when that audit cannot finish.
    if [[ "$family" == optimizer-history && ! -f "$suite/S09/bc_repair/ppo_improvement_20261018/E03_residual_g099/run_config.json" ]]; then
      if ! "$suite/S17/F01_registered/reproduction/python_cpu" scripts/resume_s19_s09_optimizer_snapshot.py; then
        printf '%s INCOMPLETE S09 retained optimizer comparisons\n' "$(date -Is)"
      fi
    fi
  fi
done
exit "$status"
