#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/S09/reference_starts
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu

wait_memory() {
  local minimum="$1"
  while ! awk -v limit="$minimum" '/^MemAvailable:/ {exit ($2 < limit)}' /proc/meminfo; do sleep 15; done
}

for mode in original recovery; do
  if [[ ! -f "$out/$mode/manifest.json" ]]; then
    if [[ -d "$out/$mode" ]]; then mv "$out/$mode" "$out/$mode.interrupted.$(date +%s%N)"; fi
    # The same-scene collector measured below 0.9 GiB while rebuilding all 42 demonstrations.
    wait_memory 3407872
    printf '%s START S09 reference state bank %s\n' "$(date -Is)" "$mode"
    "$python_cpu" scripts/collect_s19_s09_reference_starts.py --mode "$mode" --output "$out/$mode"
  fi
done

for variant in open original_uniform recovery_uniform original_balanced recovery_balanced; do
  run="$out/runs/$variant"
  if [[ -s "$run/paired_panel.json" ]]; then
    if [[ "$variant" != *_balanced || -s "$run/balanced_reset_config.json" ]]; then
      continue
    fi
    printf '%s RERUN %s because the previous trainer used uniform reference draws\n' "$(date -Is)" "$variant"
  fi
  wait_memory 5505024
  printf '%s START S09 matched training %s\n' "$(date -Is)" "$variant"
  "$python_cpu" scripts/run_s19_s09_reference_starts.py --variant "$variant"
done
"$python_cpu" scripts/run_s19_s09_reference_starts.py --report
