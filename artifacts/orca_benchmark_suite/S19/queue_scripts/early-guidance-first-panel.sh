#!/usr/bin/env bash
set -euo pipefail

out=artifacts/orca_benchmark_suite/S19/early_guidance
exec >>"$out/queue_first_panel.log" 2>&1
test -f "$out/fit/fit.json"
while ! awk '/^MemAvailable:/ {exit ($2 < 5767168)}' /proc/meminfo; do sleep 20; done
echo "$(date -Is) First eight E01 held-out states, zero PPO"
export PYTHONPATH="$PWD/Aero-Hand/sim_rl/mujoco_playground"
py=artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu
cpu=$(awk '/Cpus_allowed_list/ {split($2, a, /[-,]/); print a[1]}' /proc/self/status)
for arm in original recovery; do
  reference=artifacts/orca30/dexmv_slow_acquisition_o21/reference.npz
  if [[ "$arm" == recovery ]]; then reference="$out/fit/recovery_reference.npz"; fi
  dest="$out/first_E01_panel/$arm"
  if [[ -f "$dest/summary.json" ]]; then continue; fi
  extra=()
  if [[ -f "$dest/run_config.json" ]]; then extra=(--resume); fi
  taskset -c "$cpu" "$py" scripts/train_orca_guidance_recheck.py --arm residual \
    --reward shaped --seed 10 --init-std .7 --steps 0 --eval-start 6000 --eval-count 8 \
    --reference "$reference" --output "$dest" --compact "${extra[@]}"
done
"$py" - "$out/first_E01_panel" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, 'scripts')
from s19_guidance_scoring import check_trace
root = Path(sys.argv[1])
results = {}
initial = None
for arm in ('original', 'recovery'):
    point = root/arm/'step_000000000'
    cases = json.loads((point/'episodes.json').read_text())
    assert cases['seeds'] == list(range(6000, 6008))
    with np.load(point/'trajectories.npz', allow_pickle=False) as trace:
        if initial is None:
            initial = trace['initial_qpos']
        np.testing.assert_array_equal(initial, trace['initial_qpos'])
        results[arm] = check_trace(trace, cases).tolist()
report = dict(online_steps=0, seeds=list(range(6000, 6008)), matched_qpos=True, success=results)
(root/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)
PY
