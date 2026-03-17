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
REQUIRED_FEATURE_SET="${2:-compact_plus_inv}"
DRY_RUN="${3:-true}"
INCLUDE_WINNERS="${4:-true}"

cd "$ROOT_DIR/repo/src"

"$PYTHON_BIN" cleanup_registry_versions.py \
  --tracking-uri "$TRACKING_URI" \
  --required-feature-set "$REQUIRED_FEATURE_SET" \
  $( [[ "$INCLUDE_WINNERS" == "true" ]] && echo "--include-winner-models" ) \
  $( [[ "$DRY_RUN" == "true" ]] && echo "--dry-run" )
