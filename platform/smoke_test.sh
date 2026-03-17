#!/usr/bin/env bash
set -euo pipefail

MLFLOW_URL="${1:-http://127.0.0.1:5000}"
PROM_URL="${2:-http://127.0.0.1:9090}"
GRAFANA_URL="${3:-http://127.0.0.1:3001}"

check() {
  local url="$1"
  echo "=== $url ==="
  curl -sS -f "$url" >/dev/null
  echo "OK"
}

check "$MLFLOW_URL"
check "$PROM_URL/-/healthy"
check "$GRAFANA_URL/api/health"
