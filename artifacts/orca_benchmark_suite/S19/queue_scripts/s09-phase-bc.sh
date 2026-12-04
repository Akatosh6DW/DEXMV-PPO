#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/S09/paired_demonstrations
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
python_cpu=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu

wait_memory() {
  local minimum="${1:-5505024}"
  while ! awk -v limit="$minimum" '/^MemAvailable:/ {exit ($2 < limit)}' /proc/meminfo; do sleep 20; done
}

"$python_cpu" scripts/run_s19_s09_phase_bc.py --stage audit
if [[ ! -s "$out/coverage.json" ]]; then
  printf '%s waiting for matched demonstration replay memory\n' "$(date -Is)"
  wait_memory 3932160
  "$python_cpu" scripts/collect_s19_s09_matched_demos.py
fi
if ! "$python_cpu" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["ready_for_bc"])' "$out/coverage.json"; then
  printf '%s no physically matched teacher dataset available\n' "$(date -Is)"
  exit 1
fi

while systemctl --user is-active --quiet dexmv-s19-s09-reference-starts.service; do sleep 30; done
for seed in 13101 13102 13103; do
  for stage in bc ppo replay; do
    for arm in original recovery; do
      phase="$(dirname "$out")/phase_bc/$arm/s$seed/$stage"
      if [[ "$stage" == replay || ! -s "$phase/summary.json" ]]; then wait_memory; fi
      printf '%s START S09 seed %s %s %s\n' "$(date -Is)" "$seed" "$stage" "$arm"
      "$python_cpu" scripts/run_s19_s09_phase_bc.py --stage "$stage" --arm "$arm" --seed "$seed"
    done
  done
done
"$python_cpu" scripts/run_s19_s09_phase_bc.py --stage report
