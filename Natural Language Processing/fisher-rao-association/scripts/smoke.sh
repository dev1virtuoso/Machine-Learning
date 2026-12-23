#!/usr/bin/env bash
# FRAD end-to-end smoke test.
#
# Runs the self-contained demo, a fast subset of the test suite, and a live
# HTTP round-trip against a locally started API process on port 8123 (override
# with FRAD_SMOKE_PORT).  Everything uses the synthetic backend: no network
# access and no model weights are required.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="python3"
fi
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

HOST="127.0.0.1"
PORT="${FRAD_SMOKE_PORT:-8123}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/frad-smoke.XXXXXX")"
SERVER_PID=""

port_is_free() {
    "$PYTHON" - "$1" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket()
try:
    sock.bind(("127.0.0.1", port))
except OSError:
    raise SystemExit(1)
finally:
    sock.close()
PY
}

if ! port_is_free "$PORT"; then
    # The documented default is 8123; fall back to an ephemeral port if the
    # shared CI host already has something listening there.
    echo "warning: port $PORT is already in use; selecting a free port instead"
    PORT="$("$PYTHON" - <<'PY'
import socket

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
print(sock.getsockname()[1])
sock.close()
PY
)"
fi
BASE_URL="http://$HOST:$PORT"

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "==> FRAD smoke test ($("$PYTHON" --version 2>&1))"

# 1/3: the demo exercises concepts -> clips -> fit -> experiment end to end.
echo "==> [1/3] demo (synthetic backend, no downloads)"
"$PYTHON" -m frad demo --config configs/default.yaml

# 2/3: a fast, deterministic slice of the test suite.
echo "==> [2/3] pytest subset"
"$PYTHON" -m pytest tests/test_geometry.py tests/test_synthetic_backend.py -q

# 3/3: live API round-trip.
echo "==> [3/3] live API on $BASE_URL"
CLIP_WAV="$TMP_DIR/clip.wav" "$PYTHON" - <<'PY'
import os

import numpy as np
import soundfile as sf

sample_rate = 16000
timeline = np.arange(sample_rate // 2, dtype=np.float64) / sample_rate
waveform = (0.3 * np.sin(2.0 * np.pi * 440.0 * timeline)).astype(np.float32)
sf.write(os.environ["CLIP_WAV"], waveform, sample_rate)
PY

FRAD_CONFIG="$ROOT_DIR/configs/default.yaml" \
    "$PYTHON" -m uvicorn frad.api.app:app_factory --factory \
    --host "$HOST" --port "$PORT" --log-level warning \
    >"$TMP_DIR/server.log" 2>&1 &
SERVER_PID=$!

ready="false"
for _ in $(seq 1 80); do
    if curl -fsS "$BASE_URL/health" -o "$TMP_DIR/health.json" 2>/dev/null; then
        ready="true"
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "error: API process exited during startup" >&2
        cat "$TMP_DIR/server.log" >&2
        exit 1
    fi
    sleep 0.25
done
if [[ "$ready" != "true" ]]; then
    echo "error: API did not become ready at $BASE_URL" >&2
    cat "$TMP_DIR/server.log" >&2
    exit 1
fi
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "error: our API process exited during startup (port $PORT may be taken)" >&2
    cat "$TMP_DIR/server.log" >&2
    exit 1
fi

HEALTH_JSON="$TMP_DIR/health.json" "$PYTHON" - <<'PY'
import json
import os

payload = json.load(open(os.environ["HEALTH_JSON"], encoding="utf-8"))
assert payload["status"] == "ok", payload
assert payload["ready"] is True, payload
assert payload["backend"] == "synthetic", payload
print(f"health ok: backend={payload['backend']} concepts={payload['concepts']}")
PY

REQUEST_JSON="$TMP_DIR/request.json" CLIP_WAV="$TMP_DIR/clip.wav" "$PYTHON" - <<'PY'
import json
import os

with open(os.environ["REQUEST_JSON"], "w", encoding="utf-8") as handle:
    json.dump({"audio_path": os.environ["CLIP_WAV"], "top_k": 3}, handle)
PY

curl -fsS -X POST "$BASE_URL/analyze" \
    -H "Content-Type: application/json" \
    --data-binary "@$TMP_DIR/request.json" \
    -o "$TMP_DIR/analyze.json"

ANALYZE_JSON="$TMP_DIR/analyze.json" "$PYTHON" - <<'PY'
import json
import os

payload = json.load(open(os.environ["ANALYZE_JSON"], encoding="utf-8"))
top = payload["top_concepts"]
assert 1 <= len(top) <= 3, top
assert len({item["concept_id"] for item in top}) == len(top), top
assert all(0.0 < item["strength"] <= 1.0 for item in top), top
print("analyze ok:", [item["concept_id"] for item in top])
PY

echo "==> FRAD smoke test passed"
