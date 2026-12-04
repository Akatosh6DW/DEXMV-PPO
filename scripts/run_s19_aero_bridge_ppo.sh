#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  printf 'Usage: bash %s HISTORICAL_LOG_DIR FIT_DIR OUTPUT_DIR\n' "$0" >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
py="${AERO_PY:-/home/ll/miniconda3/envs/aero_rl/bin/python}"
exec "$py" -u "$root/scripts/run_s19_aero_matrix.py" \
  --short-archive "$1" --fit "$2" --output "$3"
