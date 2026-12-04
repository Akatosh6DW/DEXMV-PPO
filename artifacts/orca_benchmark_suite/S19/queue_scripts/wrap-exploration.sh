set -euo pipefail
suite=artifacts/orca_benchmark_suite
s19="$suite/S19"
out="$s19/S08/repeats"
exec >> "$s19/queue_wrap_exploration.log" 2>&1
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
fit="$s19/S08/map_R1/fit.json"
if [[ ! -f "$fit" ]]; then printf 'Required completed S08 mapping fit missing: %s\n' "$fit"; exit 1; fi
reference="$s19/S08/map_R1/recovery_reference.npz"
status=0
wait_memory() {
  local minimum_kib="$1"
  printf '%s waiting for %s KiB available memory\n' "$(date -Is)" "$minimum_kib"
  until awk -v minimum="$minimum_kib" '/^MemAvailable:/ {exit ($2 < minimum)}' /proc/meminfo; do
    sleep 15
  done
}
group() {
  local id="$1"; shift
  printf '%s START %s\n' "$(date --iso-8601=seconds)" "$id"
  if "$@"; then
    printf '%s DONE %s\n' "$(date --iso-8601=seconds)" "$id"
  else
    printf '%s FAILED %s\n' "$(date --iso-8601=seconds)" "$id"
    status=1
  fi
}
train() {
  local seed="$1"; shift
  if [[ ! -s "$out/s$seed/recovery_R1/summary.json" ]]; then wait_memory 4900000; fi
  "$python_cpu" scripts/run_s19_cube_matrix.py --suite S08 --seeds "$seed" --reference "$reference" --output "$out" --arms "$@" --workers 1 --retry-interrupted
}
diagnostic() {
  local stage="$1"
  local summary="$s19/S13/$stage/summary.json"
  if [[ ! -s "$summary" ]]; then wait_memory 5000000; fi
  if [[ "$stage" == E1 ]]; then
    if [[ ! -s "$summary" ]]; then
      "$python_cpu" scripts/resume_s19_s13_e1.py || return
    fi
    python3 -B scripts/report_s19_s13_e1.py
  elif [[ "$stage" == E1_push_extension* ]]; then
    if [[ ! -s "$summary" ]]; then
      "$python_cpu" scripts/resume_s19_s13_extension.py --stage "$stage" || return
    fi
    python3 -B scripts/report_s19_s13_e1.py --extension "$stage"
  elif [[ "$stage" == E2 || "$stage" == E2_validation ]]; then
    "$python_cpu" scripts/run_s19_s13_directional.py --stage "$stage"
  else
    "$python_cpu" scripts/run_s19_s13.py --stage "$stage"
  fi
}
group S08_R1_seed8501 train 8501 recovery_R1
if [[ -f "$out/s8501/recovery_R1/summary.json" ]]; then
  group S13_E0 diagnostic E0
fi
group S08_formal "$python_cpu" scripts/run_s19_s07.py --task S08 --minimum-memory-kib 4900000
if [[ -f "$out/s8501/recovery_R1/summary.json" ]]; then
  for stage in E1 E1_push_extension E1_push_extension2 E1_push_extension3 E1_push_extension4 E2 E2_validation; do
    group "S13_$stage" diagnostic "$stage"
  done
  if [[ -f "$s19/S13/E2/summary.json" && -f "$s19/S13/E2_validation/summary.json" ]]; then
    group S13_directional_analysis "$python_cpu" scripts/analyze_s13_e2.py --input "$s19/S13/E2" --extra "$s19/S13/E2_validation"
  fi
fi
exit "$status"
