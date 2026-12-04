#!/usr/bin/env bash
set -euo pipefail
suite=artifacts/orca_benchmark_suite
out="$suite/S19"
exec >> "$out/queue_pad_checkpoints.log" 2>&1
printf '%s waiting for current S19 physics batches\n' "$(date --iso-8601=seconds)"
while systemctl --user is-active --quiet dexmv-s19-resume-serial.service || systemctl --user is-active --quiet dexmv-s19-paused-fits.service || systemctl --user is-active --quiet dexmv-s19-aero-retarget.service || systemctl --user is-active --quiet dexmv-s19-aero-bridge-ppo.service || systemctl --user is-active --quiet dexmv-s19-shape-orientation.service; do sleep 20; done
python_cpu="$suite/S17/F01_registered/reproduction/python_cpu"
result=0
s07_selected() {
  for arm in original recovery_R1; do
    local run step
    if [[ "$arm" == original ]]; then run="$suite/S07/train/residual_s7101"; else run="$out/S07/recovery_R1_exact"; fi
    step=$("$python_cpu" - "$out/S07/paired_S07_seed7101_panel.json" "$arm" "$run" <<'PY'
import hashlib, json, sys
from pathlib import Path
report, arm, run = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
record = json.loads(report.read_text())['development'][arm]
step = record['selected_step']
assert hashlib.sha256((run/'metrics.csv').read_bytes()).hexdigest() == record['metrics_sha256']
assert hashlib.sha256((run/f'step_{step:09d}/params.pkl').read_bytes()).hexdigest() == record['selected_checkpoint_sha256']
print(step)
PY
    ) || return
    "$python_cpu" scripts/evaluate_s19_cube.py --task S07 --run "$run" --output "$out/S07/heldout_${arm}_selected_nominal" --steps "$step" --seed-start 74000 --count 64 --benchmarks B0_nominal --resume || return
    "$python_cpu" scripts/evaluate_s19_cube.py --task S07 --run "$run" --output "$out/S07/heldout_${arm}_selected_robust" --steps "$step" --seed-start 74000 --count 32 --benchmarks B1_position B2_yaw B3_friction B4_mass B5_push --resume || return
  done
}
s05_intermediate() {
  local arm
  for arm in original guided recovery_R1; do
    "$python_cpu" scripts/evaluate_s19_cube.py --task S05 --run "$out/S05/$arm" --output "$out/S05/heldout_${arm}_intermediate" --steps 40960 81920 122880 --seed-start 52000 --count 32 --benchmarks B0_nominal --resume || return
  done
}
printf 'START S07 selected checkpoints\n'
if s07_selected; then printf 'DONE S07 selected checkpoints\n'; else printf 'FAILED S07 selected checkpoints\n'; result=1; fi
printf 'START S05 intermediate checkpoints\n'
if s05_intermediate; then printf 'DONE S05 intermediate checkpoints\n'; else printf 'FAILED S05 intermediate checkpoints\n'; result=1; fi
exit "$result"
