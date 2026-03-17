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
EXPERIMENT="${3:-E3_GSY8B_Forecasting}"
HORIZONS="${4:-1,2,12,60}"
MODELS="${5:-baseline,xgboost,randomforest,hgb}"
TUNE_MODELS="${6:-false}"
TUNE_METHOD="${7:-random}"
TUNE_N_ITER="${8:-20}"
TUNE_CV_SPLITS="${9:-4}"
WEATHER_ENABLE="${10:-false}"
WEATHER_LAT="${11:-}"
WEATHER_LON="${12:-}"
WEATHER_MIN_ABS_CORR="${13:-0.05}"
WEATHER_MAX_FEATURES="${14:-6}"
WEATHER_TIMEZONE="${15:-UTC}"
ARTIFACT_LOCATION="${16:-mlflow-artifacts:/}"
SITE_METADATA="${17:-$ROOT_DIR/data/raw/1YearHistoricalData/solar_park_metadata.json}"
FEATURE_SET="${18:-compact_plus_inv}"
NO_MLFLOW="${19:-false}"

cd "$ROOT_DIR/repo/src"

MODELS_NORM="$(echo "$MODELS" | tr -d '[:space:]')"
if [[ "$MODELS_NORM" == *"lstm"* && "$MODELS_NORM" == *","* ]]; then
  echo "ERROR: lstm must run separately. Use --models lstm in a dedicated execution."
  echo "Example classic: baseline,xgboost,randomforest,hgb"
  echo "Example lstm: lstm"
  exit 2
fi

"$PYTHON_BIN" train.py \
  --data "$DATA_PATH" \
  --tracking-uri "$TRACKING_URI" \
  --experiment "$EXPERIMENT" \
  --horizons "$HORIZONS" \
  --models "$MODELS" \
  --run-eda \
  --tune-method "$TUNE_METHOD" \
  --tune-n-iter "$TUNE_N_ITER" \
  --tune-cv-splits "$TUNE_CV_SPLITS" \
  --weather-timezone "$WEATHER_TIMEZONE" \
  --weather-min-abs-corr "$WEATHER_MIN_ABS_CORR" \
  --weather-max-features "$WEATHER_MAX_FEATURES" \
  --artifact-location "$ARTIFACT_LOCATION" \
  --site-metadata "$SITE_METADATA" \
  --feature-set "$FEATURE_SET" \
  $( [[ "$NO_MLFLOW" == "true" ]] && echo "--no-mlflow" ) \
  $( [[ "$TUNE_MODELS" == "true" ]] && echo "--tune-models" ) \
  $( [[ "$WEATHER_ENABLE" == "true" ]] && echo "--weather-enable" ) \
  $( [[ -n "$WEATHER_LAT" ]] && echo "--weather-lat $WEATHER_LAT" ) \
  $( [[ -n "$WEATHER_LON" ]] && echo "--weather-lon $WEATHER_LON" )
