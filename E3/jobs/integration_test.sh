#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -x "$ROOT_DIR/../.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/../.venv/bin/python"
elif [[ -x "$ROOT_DIR/../../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/../../venv_amazing/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN="$(command -v python)"
fi

DATA_PATH="${1:-$ROOT_DIR/data/raw/1YearHistoricalData/gsy8b_inverter_data_fullyear_20251027_142339.csv}"
TRACKING_URI="${2:-http://127.0.0.1:5000}"
API_URL="${3:-http://127.0.0.1:3005}"
HORIZON="${4:-5m}"

cd "$ROOT_DIR/repo/src/serving"

"$PYTHON_BIN" client_test.py \
  --data "$DATA_PATH" \
  --tracking-uri "$TRACKING_URI" \
  --api-url "$API_URL" \
  --horizon "$HORIZON" \
  --srad-threshold 20.0 \
  --atol 1e-6
