#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

TRACKING_URI="${1:-http://127.0.0.1:5000}"
EXPERIMENT="${2:-E1_CPE_Profile_Detection}"
WINDOW_SECONDS="${3:-60}"
STAGE="${4:-Production}"
SITE="${5:-ORANGE}"
API_URL="${6:-http://127.0.0.1:3015}"
BENTOML_ENV_PATH="${7:-$ROOT_DIR/deploy/env/bentoml.env}"
RUN_INTEGRATION_TESTS="${8:-false}"
DATA_DIR="${9:-$ROOT_DIR/data/raw}"
DEPLOY_DIR="$ROOT_DIR/deploy"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-60}"

wait_for_health() {
  local api_url="$1"
  local deadline=$((SECONDS + HEALTH_TIMEOUT_SECONDS))

  echo "=== Wait for E1 Bento service ==="
  until curl -sS -f "$api_url/health" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      echo "Timed out waiting for $api_url/health after ${HEALTH_TIMEOUT_SECONDS}s" >&2
      return 1
    fi
    sleep 2
  done
  echo "Service is healthy at $api_url"
}

echo "=== Promote winner and sync Bento env ==="
bash "$ROOT_DIR/jobs/promote_cpe_profile.sh" \
  "$TRACKING_URI" \
  "$EXPERIMENT" \
  "$WINDOW_SECONDS" \
  false \
  "$STAGE" \
  "$SITE" \
  "$BENTOML_ENV_PATH"

echo
echo "=== Rebuild E1 Bento container ==="
(
  cd "$DEPLOY_DIR"
  docker compose up -d --build bentoml
)

echo
wait_for_health "$API_URL"

echo
echo "=== Reload E1 Bento service ==="
bash "$ROOT_DIR/jobs/reload_all.sh" "" "$API_URL" true

echo
echo "=== Healthcheck E1 Bento service ==="
bash "$ROOT_DIR/jobs/healthcheck.sh" "$API_URL"

if [[ "$RUN_INTEGRATION_TESTS" == "true" ]]; then
  echo
  echo "=== Integration tests ==="
  bash "$ROOT_DIR/jobs/integration_test_all.sh" "$DATA_DIR" "$TRACKING_URI" "$API_URL"
fi

echo
echo "Promotion and deployment completed."
