#!/usr/bin/env bash
set -euo pipefail
exec >>'artifacts/orca_benchmark_suite/S19/S08/queue_formal.log' 2>&1
echo "$(date -Is) waiting for the serial experiment queue"
for unit in resume-serial paused-fits aero-retarget aero-bridge-ppo shape-orientation pad-checkpoints disturbance-curriculum cube-matrix wrap-exploration ball-matrix early-cube-full cylinder-matrix shape-transfer-pilots s16-push-wide s18-full s12-full cap-formal s07-formal pose-formal s14-formal s08-ref-probe; do
  while systemctl --user is-active --quiet "dexmv-s19-$unit.service"; do sleep 20; done
done
echo "$(date -Is) S08 selected-checkpoint and gain-controlled evaluation starts"
exec 'artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu' scripts/run_s19_s07.py --task S08
