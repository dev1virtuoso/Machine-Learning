"""Offline HTTP API tests using the scripted mock backend.

No real model and no network: every LLM path is served by :class:`MockBackend`
and every algebra path by the exact VM.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from topobind import __version__
from topobind.groups.families import get_group
from topobind.llm.backends import MockBackend
from topobind.server.app import create_app
from topobind.tasks.binding import BindingGenerator, codebook, value_to_element
from topobind.vm import compile_binding

S3 = get_group("S3")
VALUES = codebook(S3)

FORMAL_TEXT = "x0 = a\nx1 = x0\nx2 = x1\nQuery: x2"
VARIABLES = ["x0", "x1", "x2"]

VALID_DSL = json.dumps(
    {
        "statements": [
            {"kind": "assign", "target": "x0", "value": "a"},
            {"kind": "alias", "target": "x1", "source": "x0"},
            {"kind": "alias", "target": "x2", "source": "x1"},
        ],
        "query": "x2",
    }
)


def _client(responses: list[str] | None = None) -> TestClient:
    """Build a fresh app whose backend has enough scripted responses."""
    return TestClient(
        create_app(MockBackend(responses if responses is not None else [VALID_DSL] * 8))
    )


@pytest.fixture()
def client() -> TestClient:
    """Provide a fresh test client backed by the scripted mock backend."""
    return _client()


def _generated_program():
    instance = BindingGenerator(group_name="S3", n_vars=5, chain_depth=3, seed=5).sample()
    return instance, compile_binding(instance, S3)


# --------------------------------------------------------------------------- meta


def test_health_reports_version_and_backend(client: TestClient) -> None:
    """``GET /health`` reports status, version and resolved backend."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["backend"] == "mock"


def test_groups_endpoint_lists_registry(client: TestClient) -> None:
    """``GET /v1/groups`` lists the registry with group invariants."""
    response = client.get("/v1/groups")
    assert response.status_code == 200
    groups = {entry["name"]: entry for entry in response.json()}
    assert "S3" in groups
    assert groups["S3"]["order"] == 6
    assert groups["S3"]["abelian"] is False
    assert groups["S3"]["n_conjugacy_classes"] == 3


def test_root_discovery_payload(client: TestClient) -> None:
    """``GET /`` returns a small discovery payload."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "topobind"


# --------------------------------------------------------------------------- vm endpoints


def test_execute_returns_answer_and_certificate(client: TestClient) -> None:
    """``POST /v1/execute`` returns the exact answer and a valid certificate."""
    instance, program = _generated_program()
    response = client.post("/v1/execute", json={"program": program.to_json()})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    expected = list(value_to_element(S3, instance.answer))
    assert body["answer"] == expected
    assert body["certificate"]["valid"] is True
    assert body["certificate"]["program_digest"] == program.digest()
    assert body["certificate"]["ledger"]


def test_execute_rejects_malformed_program(client: TestClient) -> None:
    """A malformed program payload is rejected with HTTP 400."""
    response = client.post("/v1/execute", json={"program": {"group": "S3"}})
    assert response.status_code == 400
    assert "detail" in response.json()


def test_execute_rejects_unknown_group(client: TestClient) -> None:
    """An unknown group name is rejected with HTTP 400."""
    response = client.post(
        "/v1/execute",
        json={"program": {"group": "not-a-group", "n_sites": 2, "ops": [], "answer_site": 0}},
    )
    assert response.status_code == 400


def test_verify_accepts_valid_program(client: TestClient) -> None:
    """``POST /v1/verify`` accepts a well-formed, certified program."""
    _, program = _generated_program()
    response = client.post("/v1/verify", json={"program": program.to_json()})
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["problems"] == []
    assert body["certificate"]["valid"] is True


def test_verify_rejects_structurally_invalid_program(client: TestClient) -> None:
    """``POST /v1/verify`` rejects a structurally invalid program."""
    payload = {
        "topobind_ir": 1,
        "group": "S3",
        "n_sites": 2,
        "answer_site": 0,
        "initial_charges": [],
        "ops": [{"op": "braid", "args": [5]}],
    }
    response = client.post("/v1/verify", json={"program": payload})
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert body["problems"]


# --------------------------------------------------------------------------- semantic endpoints


def test_compile_returns_certified_program(client: TestClient) -> None:
    """``POST /v1/compile`` returns a certified program and decoded answer."""
    response = client.post(
        "/v1/compile",
        json={"text": FORMAL_TEXT, "variables": VARIABLES, "values": list(VALUES)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["answer_name"] == "a"
    assert body["program"] is not None
    assert body["certificate"]["valid"] is True
    assert body["backend"] == "mock"


def test_compile_invalid_text_returns_valid_false() -> None:
    """Unparsable text yields HTTP 200 with ``valid=false`` and problems."""
    broken = _client(["not json"] * 3)
    response = broken.post(
        "/v1/compile",
        json={"text": "this is not a program", "variables": VARIABLES},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert body["problems"]


def test_compile_unknown_group_is_bad_request(client: TestClient) -> None:
    """An unknown group on ``/v1/compile`` is an HTTP 400."""
    response = client.post("/v1/compile", json={"text": FORMAL_TEXT, "group": "nope"})
    assert response.status_code == 400


def test_compile_backend_failure_is_service_unavailable() -> None:
    """A backend transport failure surfaces as HTTP 503."""
    client = TestClient(create_app(MockBackend([])))
    response = client.post("/v1/compile", json={"text": FORMAL_TEXT})
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "backend_unavailable"


def test_reason_returns_answer_with_certificate(client: TestClient) -> None:
    """``POST /v1/reason`` returns the answer, program and certificate."""
    response = client.post(
        "/v1/reason",
        json={"text": FORMAL_TEXT, "variables": VARIABLES, "values": list(VALUES)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["answer_name"] == "a"
    assert body["certificate"]["valid"] is True
    assert body["program"] is not None
    assert isinstance(body["latency_ms"], (int, float))


def test_cors_allows_localhost_origin(client: TestClient) -> None:
    """CORS headers are present for a localhost origin."""
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") in {
        "http://localhost:5173",
        "*",
    }
