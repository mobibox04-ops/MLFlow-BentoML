#!/usr/bin/env bash
set -euo pipefail

API_URLS="${1:-http://127.0.0.1:3005,http://127.0.0.1:3010,http://127.0.0.1:3060}"

IFS=',' read -r -a URL_ARR <<< "$API_URLS"
for API_URL in "${URL_ARR[@]}"; do
  echo "=== $API_URL/health ==="
  curl -sS -f -X POST "$API_URL/health" \
    -H "Content-Type: application/json" \
    -d '{}' ; echo
done
