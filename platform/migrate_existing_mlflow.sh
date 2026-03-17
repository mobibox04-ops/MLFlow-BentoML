#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$SCRIPT_DIR"

SRC="${1:-$ROOT_DIR/../E3/mlflow}"
DST="${2:-$ROOT_DIR/state/mlflow}"

mkdir -p "$DST"

if [[ ! -d "$SRC" ]]; then
  echo "Source not found: $SRC" >&2
  exit 1
fi

if [[ -n "$(find "$DST" -mindepth 1 -maxdepth 1 2>/dev/null)" ]]; then
  echo "Destination is not empty: $DST" >&2
  echo "If you really want to overwrite, clear it first." >&2
  exit 1
fi

cp -a "$SRC"/. "$DST"/
echo "Copied MLflow state from $SRC to $DST"
