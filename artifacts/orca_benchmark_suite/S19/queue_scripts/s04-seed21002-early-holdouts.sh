#!/usr/bin/env bash
set -euo pipefail

suite=artifacts/orca_benchmark_suite
seed_path="$suite/S19/cube/s21002"
runner="$suite/S17/F01_registered/reproduction/python_cpu"
exec >> "$seed_path/queue_paired_early_holdouts.log" 2>&1

committed() {
    local run="$1"
    [[ -s "$run/step_000163840/params.pkl" && -s "$run/metrics.csv" ]] &&
        awk -F, 'NR==1 {for (i=1;i<=NF;i++) if ($i=="step") column=i}
                  column && $column==163840 {found=1} END {exit !found}' "$run/metrics.csv"
}

while systemctl --user is-active --quiet dexmv-s19-s04-s21002-ready-controls.service; do sleep 15; done
for arm in recovery_R1 original; do
    run="$seed_path/$arm"
    output="$seed_path/heldout_${arm}_S04"
    printf '%s Waiting for the committed 163840-step %s checkpoint and replay memory\n' "$(date -Is)" "$arm"
    until committed "$run"; do
        if ! systemctl --user is-active --quiet dexmv-s19-s04-s21002-paired-training.service; then
            printf 'Training ended before the required checkpoint was committed for %s\n' "$arm" >&2
            exit 1
        fi
        sleep 15
    done
    if [[ ! -f "$output/complete.json" ]]; then
        until awk '/^MemAvailable:/ {exit ($2 < 2550000)}' /proc/meminfo; do sleep 15; done
        "$runner" scripts/evaluate_s19_cube.py --resume --run "$run" --output "$output" \
            --steps 0 163840 --seed-start 81000 --count 100 --benchmarks B0_nominal --save-initial-states
    fi
    "$runner" scripts/report_s19_s04_panel.py
done
