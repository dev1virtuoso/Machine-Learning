#!/usr/bin/env bash
# Start the API on the offline hash backend and exercise every endpoint.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${BASE:-http://127.0.0.1:8011}"
export MTG_BACKEND=hash
.venv/bin/mtg serve --port 8011 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf "$BASE/healthz" >/dev/null; then break; fi
  sleep 1
done

echo "healthz:  $(curl -s "$BASE/healthz")"
echo "worlds:   $(curl -s "$BASE/v1/worlds" | head -c 200)"
echo "parse:    $(curl -s -X POST "$BASE/v1/parse" -H 'content-type: application/json' -d '{"text":"Every man runs."}' | head -c 200)"
echo "ground:   $(curl -s -X POST "$BASE/v1/ground" -H 'content-type: application/json' -d '{"text":"Anna runs."}')"
echo "verify:   $(curl -s -X POST "$BASE/v1/verify" -H 'content-type: application/json' -d '{"claim":"Anna likes Ben.","facts":["Anna likes Ben."]}' | head -c 200)"
