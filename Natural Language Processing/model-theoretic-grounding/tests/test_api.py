"""HTTP API tests using the offline hash backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mtg.api.main import create_app
from mtg.app import GroundingSystem


@pytest.fixture()
def client(tiny_bundle, lexicon, fixed_world):
    system = GroundingSystem(
        lexicon,
        tiny_bundle["backend"],
        tiny_bundle["bundle"],
        tiny_bundle["config"],
        worlds=[fixed_world],
    )
    app = create_app(system=system)
    with TestClient(app) as test_client:
        yield test_client


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["backend"] == "hash"
    assert payload["probes"] is True


def test_parse_endpoint(client):
    response = client.post("/v1/parse", json={"text": "Every man runs."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["n_parses"] >= 1
    assert payload["parses"][0]["lf"].startswith("forall")


def test_ground_endpoint(client):
    response = client.post("/v1/ground", json={"text": "Anna runs."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in ("supported", "contradicted", "unverifiable")
    assert payload["world_id"] == "test-world"
    assert "scores" in payload


def test_ground_unknown_world_returns_404(client):
    response = client.post("/v1/ground", json={"text": "Anna runs.", "world_id": "nope"})
    assert response.status_code == 404


def test_verify_endpoint_induces_a_model(client):
    response = client.post(
        "/v1/verify",
        json={"claim": "Anna likes Ben.", "facts": ["Anna likes Ben.", "Ben is tall."]},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["symbolic"]["status"] == "true"


def test_worlds_endpoints(client):
    listing = client.get("/v1/worlds").json()
    assert listing["worlds"][0]["id"] == "test-world"
    created = client.post("/v1/worlds", json={"seed": 3, "world_id": "gen-1"})
    assert created.status_code == 200
    assert created.json()["id"] == "gen-1"
    fetched = client.get("/v1/worlds/gen-1")
    assert fetched.status_code == 200
    assert fetched.json()["context"]


def test_info_endpoint(client):
    payload = client.get("/v1/info").json()
    assert payload["lexicon"]["entries"] > 0
    assert payload["probes"]["parameters"] < 1_000_000
