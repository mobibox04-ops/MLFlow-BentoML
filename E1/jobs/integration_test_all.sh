#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="${1:-$ROOT_DIR/data/raw}"
TRACKING_URI="${2:-http://127.0.0.1:5000}"
API_URL="${3:-http://127.0.0.1:3015}"
WINDOW_SECONDS="${4:-60}"
if [[ -x "$ROOT_DIR/../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../venv_amazing/bin/python}"
elif [[ -x "$ROOT_DIR/../../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../venv_amazing/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

cd "$ROOT_DIR/repo/src/serving"

run_case() {
  local DATA_FILE="$1"

  echo "=== Integration test file=${DATA_FILE} ==="
  "$PYTHON_BIN" client_test.py \
    --data "$DATA_DIR/$DATA_FILE" \
    --tracking-uri "$TRACKING_URI" \
    --api-url "$API_URL" \
    --window-seconds "$WINDOW_SECONDS"
}

run_case CPE_normal.csv
run_case CPE_medium.csv
run_case CPE_high.csv

echo "All CPE binary profile checks passed."
