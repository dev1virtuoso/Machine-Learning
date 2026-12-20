"""HTTP serving tests using FastAPI's TestClient."""

from __future__ import annotations

import json

import pytest
import torch

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from ncalg.serve import create_app  # noqa: E402
from ncalg.train import train_and_evaluate  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("serve")
    exp = {
        "suite": "serve_test",
        "variant": "nc_s3",
        "task": {
            "kind": "permutation",
            "train_lengths": [2, 3],
            "ood_lengths": [5],
            "n_train_per_class": 4,
            "n_val_per_class": 4,
            "n_iid": 60,
            "n_ood": 60,
            "seed": 0,
            "include_ceiling": False,
        },
        "model": {
            "kind": "operator",
            "algebra": "s3",
            "fixed_generators": True,
            "compose": "ordered",
            "hidden": 16,
        },
        "train": {"epochs": 10, "batch_size": 16, "lr": 0.01, "device": "cpu"},
        "seed": 0,
    }
    path = tmp / "run"
    train_and_evaluate(exp, path)
    return path


@pytest.fixture(scope="module")
def client(run_dir):
    app = create_app(run_dir, device="cpu")
    return TestClient(app)


def test_health_and_info(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/v1/info").json()
    assert info["kind"] == "algebra"
    assert info["algebra"]["name"] == "R[S3]"
    assert info["vocab_size"] == 7


def test_classify(client):
    resp = client.post("/v1/classify", json={"texts": ["e (012)", "(012) e"], "top_k": 3})
    assert resp.status_code == 200
    payload = resp.json()
    assert len(payload["predictions"]) == 2
    probs = payload["predictions"][0]["top_k"]
    assert len(probs) == 3
    assert sum(p["probability"] for p in probs) <= 1.0 + 1e-6
    assert all(0 <= p["label"] < 6 for p in probs)


def test_compose_reports_noncommutativity(client):
    resp = client.post("/v1/compose", json={"texts": ["(012) (01)", "(01)"]})
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert results[0]["norm"] > 0
    assert results[0]["relative_noncommutativity"] > 1e-6
    assert results[1]["token_count"] == 1


def test_unknown_tokens_are_neutral(client):
    resp = client.post("/v1/classify", json={"texts": ["not-a-token"], "top_k": 1})
    assert resp.status_code == 200


def test_qwen_checkpoint_rejected_if_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path / "does-not-exist")


def test_saved_config_is_json_serialisable(run_dir):
    payload = json.loads((run_dir / "config.json").read_text())
    assert payload["model"]["algebra"] == "s3"
