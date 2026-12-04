#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
out="$suite/S19/S09/mapping_ablation"
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
runner=scripts/run_s19_s09_mapping_ablation.py

wait_memory() {
  local minimum="${1:-5505024}"
  while ! awk -v minimum="$minimum" '/^MemAvailable:/ {exit ($2 < minimum)}' /proc/meminfo; do sleep 20; done
}

for seed in 9101 9102 9103; do
  if [[ "$seed" != 9101 ]]; then
    until [[ -f "$suite/S19/S09/formal/paired_s${seed}.json" ]]; do
      systemctl --user is-active --quiet dexmv-s19-pose-formal.service
      sleep 30
    done
  fi
  if [[ ! -s "$out/nominal_s${seed}_training.json" ]]; then
    printf '%s WAIT MEMORY S09 nominal seed %s\n' "$(date -Is)" "$seed"
    wait_memory
    printf '%s START S09 nominal seed %s\n' "$(date -Is)" "$seed"
  fi
  "$python_cpu" "$runner" --stage train --seed "$seed"
  if [[ "$seed" == 9101 ]]; then
    if [[ ! -s "$out/paired_s9101_uniform.json" ]]; then
      for step in 000000000 000040960 000081920 000122880 000163840; do
        until [[ -s "$suite/S19/S09/heldout_curves/recovery_s9101/uniform/step_$step.json" ]]; do
          systemctl --user is-active --quiet dexmv-s19-shape-orientation.service
          sleep 20
        done
      done
      printf '%s WAIT MEMORY S09 uniform replay\n' "$(date -Is)"
      wait_memory 4456448
      printf '%s START S09 uniform replay\n' "$(date -Is)"
      "$python_cpu" "$runner" --stage replay --seed "$seed" --strata uniform
      printf '%s DONE S09 uniform replay\n' "$(date -Is)"
    fi
    until [[ -f "$suite/S19/S09/paired_uniform_s9101.json" && -f "$suite/S19/S09/paired_directional_s9101.json" ]]; do
      systemctl --user is-active --quiet dexmv-s19-shape-orientation.service
      sleep 25
    done
  fi
  wait_memory
  "$python_cpu" "$runner" --stage replay --seed "$seed"
  printf '%s DONE S09 nominal seed %s\n' "$(date -Is)" "$seed"
done
