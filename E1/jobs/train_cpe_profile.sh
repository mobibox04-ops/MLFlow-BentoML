#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="${1:-$ROOT_DIR/data/raw}"
TRACKING_URI="${2:-http://127.0.0.1:5000}"
EXPERIMENT="${3:-E1_CPE_Profile_Detection}"
WINDOW_SECONDS="${4:-60}"
STRIDE_SECONDS="${5:-60}"
MIN_POINTS="${6:-4}"
MODELS="${7:-baseline,logreg,randomforest,hgb}"
TUNE_MODELS="${8:-false}"
TUNE_N_ITER="${9:-15}"
TUNE_CV_SPLITS="${10:-4}"
NO_MLFLOW="${11:-false}"
ARTIFACT_LOCATION="${12:-mlflow-artifacts:/}"
if [[ -x "$ROOT_DIR/../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../venv_amazing/bin/python}"
elif [[ -x "$ROOT_DIR/../../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../venv_amazing/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

cd "$ROOT_DIR/repo/src"

ARGS=(
  --data-dir "$DATA_DIR"
  --tracking-uri "$TRACKING_URI"
  --experiment "$EXPERIMENT"
  --window-seconds "$WINDOW_SECONDS"
  --stride-seconds "$STRIDE_SECONDS"
  --min-points "$MIN_POINTS"
  --models "$MODELS"
  --tune-n-iter "$TUNE_N_ITER"
  --tune-cv-splits "$TUNE_CV_SPLITS"
  --artifact-location "$ARTIFACT_LOCATION"
)

if [[ "$TUNE_MODELS" == "true" ]]; then
  ARGS+=(--tune-models)
fi

if [[ "$NO_MLFLOW" == "true" ]]; then
  ARGS+=(--no-mlflow)
fi

"$PYTHON_BIN" train_cpe_profile.py "${ARGS[@]}"
