#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

TRACKING_URI="${1:-http://127.0.0.1:5000}"
EXPERIMENT="${2:-E1_CPE_Profile_Detection}"
WINDOW_SECONDS="${3:-60}"
DRY_RUN="${4:-false}"
STAGE="${5:-Production}"
SITE="${6:-ORANGE}"
BENTOML_ENV_PATH="${7:-$ROOT_DIR/deploy/env/bentoml.env}"
if [[ -x "$ROOT_DIR/../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../venv_amazing/bin/python}"
elif [[ -x "$ROOT_DIR/../../venv_amazing/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../venv_amazing/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

cd "$ROOT_DIR/repo/src"

PROMOTE_OUTPUT="$($PYTHON_BIN select_and_promote_cpe_profile.py \
  --tracking-uri "$TRACKING_URI" \
  --experiment "$EXPERIMENT" \
  --window-seconds "$WINDOW_SECONDS" \
  --stage "$STAGE" \
  --site "$SITE" \
  --model-family auto \
  --candidate-families baseline,logreg,randomforest,hgb \
  --min-test-balanced-accuracy 0.90 \
  --min-transition-score 0.95 \
  --update-winner-model \
  $( [[ "$DRY_RUN" == "true" ]] && echo "--dry-run" )
)"

echo "$PROMOTE_OUTPUT"

LOGGED_MODEL_ID="$(printf '%s\n' "$PROMOTE_OUTPUT" | sed -n 's/^RESULT_LOGGED_MODEL_ID=//p' | tail -n 1)"

if [[ "$DRY_RUN" != "true" && -n "$LOGGED_MODEL_ID" ]]; then
  NEW_URI="models:/$LOGGED_MODEL_ID"
  TMP_FILE="$(mktemp)"

  if [[ -f "$BENTOML_ENV_PATH" ]] && grep -q '^MODEL_URI=' "$BENTOML_ENV_PATH"; then
    sed "s|^MODEL_URI=.*|MODEL_URI=${NEW_URI}|" "$BENTOML_ENV_PATH" > "$TMP_FILE"
  else
    if [[ -f "$BENTOML_ENV_PATH" ]]; then
      cat "$BENTOML_ENV_PATH" > "$TMP_FILE"
    fi
    if [[ -s "$TMP_FILE" ]]; then
      printf '\n' >> "$TMP_FILE"
    fi
    printf '%s=%s\n' "MODEL_URI" "$NEW_URI" >> "$TMP_FILE"
  fi

  mv "$TMP_FILE" "$BENTOML_ENV_PATH"
  echo "Updated $BENTOML_ENV_PATH -> MODEL_URI=${NEW_URI}"
elif [[ "$DRY_RUN" != "true" ]]; then
  echo "Warning: no logged model id returned; $BENTOML_ENV_PATH was not updated." >&2
fi
