#!/usr/bin/env bash
set -euo pipefail

TOKEN="${1:-}"
API_URLS="${2:-http://127.0.0.1:3005,http://127.0.0.1:3010,http://127.0.0.1:3060}"
WARMUP="${3:-true}"

IFS=',' read -r -a URL_ARR <<< "$API_URLS"
for API_URL in "${URL_ARR[@]}"; do
  echo "=== reload $API_URL ==="
  curl -sS -f -X POST "$API_URL/reload" \
    -H "Content-Type: application/json" \
    -d "{\"token\":\"$TOKEN\",\"warmup\":$WARMUP}"
  echo
done

