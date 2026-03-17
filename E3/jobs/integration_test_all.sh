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
API_5M="${3:-http://127.0.0.1:3005}"
API_10M="${4:-http://127.0.0.1:3010}"
API_60M="${5:-http://127.0.0.1:3060}"
ATOL="${6:-1e-6}"
API_WEATHER_SOURCE="${7:-service}"

cd "$ROOT_DIR/repo/src/serving"

echo "=== Integration test 5m ==="
"$PYTHON_BIN" client_test.py \
  --data "$DATA_PATH" \
  --tracking-uri "$TRACKING_URI" \
  --api-url "$API_5M" \
  --horizon 5m \
  --srad-threshold 20.0 \
  --atol "$ATOL" \
  --weather-fetch-if-needed \
  --api-weather-source "$API_WEATHER_SOURCE"

echo "=== Integration test 10m ==="
"$PYTHON_BIN" client_test.py \
  --data "$DATA_PATH" \
  --tracking-uri "$TRACKING_URI" \
  --api-url "$API_10M" \
  --horizon 10m \
  --srad-threshold 20.0 \
  --atol "$ATOL" \
  --weather-fetch-if-needed \
  --api-weather-source "$API_WEATHER_SOURCE"

echo "=== Integration test 60m ==="
"$PYTHON_BIN" client_test.py \
  --data "$DATA_PATH" \
  --tracking-uri "$TRACKING_URI" \
  --api-url "$API_60M" \
  --horizon 60m \
  --srad-threshold 20.0 \
  --atol "$ATOL" \
  --weather-fetch-if-needed \
  --api-weather-source "$API_WEATHER_SOURCE"

echo "All horizons passed."
