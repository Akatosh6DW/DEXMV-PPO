#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_guidance
exec >>"$out/queue_labels.log" 2>&1
echo "$(date -Is) Waiting for physical smoke to finish"
while systemctl --user is-active --quiet dexmv-s19-early-guidance-smoke.service; do sleep 15; done
test -f "$out/labels_smoke/complete.json"
while ! awk '/^MemAvailable:/ {exit ($2 < 5767168)}' /proc/meminfo; do sleep 20; done

py=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
model=artifacts/orca_residual/models/cube.xml
ref=artifacts/orca30/dexmv_slow_acquisition_o21/reference.npz
cpu=$(awk '/Cpus_allowed_list/ {split($2, a, /[-,]/); print a[1]}' /proc/self/status)
collect() {
  local split=$1 start=$2 count=$3
  local folder="$out/labels_$split"
  local extra=()
  if [[ -f "$folder/protocol.json" ]]; then extra=(--resume); fi
  echo "$(date -Is) START $split"
  taskset -c "$cpu" "$py" scripts/s19_cube_retarget.py --task early_cube --model "$model" --reference "$ref" \
    --output "$folder" --benchmarks B0_nominal --seed-start "$start" --count "$count" \
    --force .10 .18 "${extra[@]}"
}
collect train 69320 8
collect validation 69420 4
if [[ ! -f "$out/fit/fit.json" ]]; then
  staged=$(mktemp -d "$out/.fit.XXXXXX")
  taskset -c "$cpu" "$py" scripts/fit_s19_cube_retarget.py --task early_cube --model "$model" \
    --reference "$ref" --train "$out/labels_train" --valid "$out/labels_validation" --output "$staged/results"
  mv "$staged/results" "$out/fit"
  rmdir "$staged"
fi
echo "$(date -Is) Fitted 36 mm cube retarget"
