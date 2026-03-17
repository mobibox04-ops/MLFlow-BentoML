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

TRACKING_URI="${1:-http://127.0.0.1:5000}"
EXPERIMENT="${2:-E3_GSY8B_Forecasting}"
DRY_RUN="${3:-false}"
AUTO_RELOAD="${4:-false}"
ADMIN_TOKEN="${5:-}"
API_URLS="${6:-http://127.0.0.1:3005,http://127.0.0.1:3010,http://127.0.0.1:3060}"
VALIDATE_CONTRACT="${7:-true}"
REQUIRED_FEATURE_SET="${8:-compact_plus_inv}"

cd "$ROOT_DIR/repo/src"

"$PYTHON_BIN" select_and_promote.py \
  --tracking-uri "$TRACKING_URI" \
  --experiment "$EXPERIMENT" \
  --horizons-minutes 5,10,60 \
  --stage-map 5=Production,10=Production,60=Staging \
  --model-family auto \
  --candidate-families xgboost,randomforest,hgb,baseline \
  --update-winner-model \
  $( [[ -n "$REQUIRED_FEATURE_SET" ]] && echo "--required-feature-set $REQUIRED_FEATURE_SET" ) \
  $( [[ "$VALIDATE_CONTRACT" == "true" ]] && echo "--validate-serving-contract" ) \
  --alpha 1.0 \
  --beta-r2 0.5 \
  --max-gap 0.45 \
  $( [[ "$DRY_RUN" == "true" ]] && echo "--dry-run" )

if [[ "$AUTO_RELOAD" == "true" && "$DRY_RUN" != "true" ]]; then
  bash "$ROOT_DIR/jobs/reload_all.sh" "$ADMIN_TOKEN" "$API_URLS" true
fi
