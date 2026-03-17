#!/usr/bin/env bash
set -euo pipefail

API_URL="${1:-http://127.0.0.1:3015}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"
bash jobs/healthcheck.sh "$API_URL"
