"""Integration tests for the FastAPI guard server (skipped if fastapi is absent)."""

from __future__ import annotations

import json

import pytest

fastapi = pytest.importorskip("fastapi", reason="the server extras are not installed")
testclient = pytest.importorskip("fastapi.testclient", reason="the server extras are not installed")
TestClient = testclient.TestClient

from sheafscope.runtime.config import RuntimeConfig
from sheafscope.runtime.server import create_app

LEVELS = {"coherent", "watch", "incoherent"}


@pytest.fixture(scope="module")
def client():
    config = RuntimeConfig(
        backend={"name": "synthetic"},
        analysis={"mode": "fast"},
        guard_mode="monitor",
        analyzer_warmup=False,
    )
    app = create_app(config)
    with TestClient(app) as test_client:
        yield test_client


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["backend"] == "synthetic"
    assert body["guard_mode"] == "monitor"
    assert body["uptime_s"] >= 0.0


def test_readyz(client):
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_coherence_endpoint(client):
    response = client.post(
        "/v1/coherence",
        json={"prompt": "What is X?", "response": "X is 100. X is 200."},
    )
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["level"] in LEVELS
    assert body["schema_version"]
    assert "layers" in body and "timing_ms" in body
    # The response body must be JSON round-trippable (wire contract).
    assert json.loads(json.dumps(body)) == body


def test_chat_completions_non_streaming(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "synthetic",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 16,
            "stream": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"] and body["choices"][0]["message"]["content"]
    guard = body["x_sheafscope"]
    assert 0.0 <= guard["score"] <= 1.0
    assert guard["level"] in LEVELS
    assert "action" in guard


def test_chat_completions_rejects_streaming(client):
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_coherence_validates_payload(client):
    response = client.post("/v1/coherence", json={"prompt": "", "response": "x"})
    assert response.status_code == 422
