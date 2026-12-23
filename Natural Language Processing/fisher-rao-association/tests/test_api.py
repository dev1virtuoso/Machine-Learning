"""HTTP API integration tests for the FRAD FastAPI service.

The app is built with :func:`frad.api.app.create_app` from an in-memory
synthetic configuration (no model weights, no network).  The upload endpoints
use ``multipart/form-data``, which requires the ``python-multipart`` package
declared in the project's ``serve`` extra; if that optional dependency is
missing the whole module skips with an actionable message instead of erroring.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

if importlib.util.find_spec("multipart") is None and importlib.util.find_spec("python_multipart") is None:
    pytest.skip(
        "python-multipart is not installed (pyproject extra 'serve'); "
        "install with: pip install '.[serve]'",
        allow_module_level=True,
    )

from fastapi.testclient import TestClient

from frad.api.app import create_app
from frad.config import AppConfig

N_CONCEPTS = 6
SAMPLE_RATE = 16000
CLIP_SECONDS = 0.5


def _write_concepts(path) -> None:
    payload = {
        "name": "api-test",
        "prompt_templates": ["the sound of {label}", "{label}"],
        "concepts": [
            {"id": f"c{i}", "label": f"concept {i}", "category": "test"} for i in range(N_CONCEPTS)
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_wav(path) -> None:
    timeline = np.arange(int(CLIP_SECONDS * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    waveform = (0.3 * np.sin(2.0 * np.pi * 440.0 * timeline)).astype(np.float32)
    sf.write(path, waveform, SAMPLE_RATE)


def _config(concepts_path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "backend": {
                "name": "synthetic",
                "device": "cpu",
                "target_sample_rate": SAMPLE_RATE,
                "max_audio_seconds": 2.0,
                "synthetic_dim": 16,
                "synthetic_noise": 2.0,
                "synthetic_sigma": 3.0,
            },
            "concepts": {
                "path": str(concepts_path),
                "prompt_templates": ["the sound of {label}", "{label}"],
            },
            "geometry": {
                "anchor_mode": "text",
                "calibration": "temperature",
                "baseline": "euclidean",
                "geodesic_points": 17,
            },
            "experiment": {"n_trials": 30, "bootstrap_samples": 50, "latency_repeats": 10},
            "seed": 2024,
        }
    )


@pytest.fixture(scope="module")
def api(tmp_path_factory) -> SimpleNamespace:
    tmp_dir = tmp_path_factory.mktemp("api")
    concepts_path = tmp_dir / "concepts.yaml"
    wav_path = tmp_dir / "clip.wav"
    _write_concepts(concepts_path)
    _write_wav(wav_path)

    config = _config(concepts_path)
    app = create_app(config)
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client,
            config=config,
            tmp_dir=tmp_dir,
            wav_path=wav_path,
            concept_ids=[f"c{i}" for i in range(N_CONCEPTS)],
        )


# --------------------------------------------------------------------- meta
def test_health_reports_a_ready_synthetic_service(api: SimpleNamespace) -> None:
    response = api.client.get("/health")

    assert response.status_code == 200
    assert "x-process-time-ms" in response.headers
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["backend"] == "synthetic"
    assert payload["concepts"] == N_CONCEPTS
    assert payload["load_seconds"] >= 0.0


def test_concepts_endpoint_lists_the_vocabulary(api: SimpleNamespace) -> None:
    response = api.client.get("/concepts")

    assert response.status_code == 200
    payload = response.json()
    assert payload["n_concepts"] == N_CONCEPTS
    returned_ids = [concept["id"] for concept in payload["concepts"]]
    assert returned_ids == api.concept_ids
    for concept in payload["concepts"]:
        assert concept["label"]
        assert concept["category"] == "test"


def test_info_endpoint_exposes_geometry_and_service_state(api: SimpleNamespace) -> None:
    response = api.client.get("/info")

    assert response.status_code == 200
    payload = response.json()
    assert payload["backend"]["name"] == "synthetic"
    assert payload["concepts"]["n_concepts"] == N_CONCEPTS
    assert payload["space"]["curvature"] == pytest.approx(0.25)
    assert payload["space"]["metric"] == "fisher_rao"
    assert payload["service"]["load_seconds"] >= 0.0
    assert payload["service"]["requests"] >= 0


def test_metrics_endpoint_reports_latency(api: SimpleNamespace) -> None:
    # Analysis calls are the ones tracked by the service latency counter.
    assert api.client.post("/analyze", json={"audio_path": str(api.wav_path), "top_k": 2}).status_code == 200
    response = api.client.get("/metrics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["requests"] >= 1
    assert payload["errors"] >= 0
    assert set(payload["latency_ms"]) == {"p50", "p95", "max"}
    assert payload["latency_ms"]["max"] >= 0.0


# ------------------------------------------------------------------ analyze
def test_analyze_ranks_concepts_for_an_audio_path(api: SimpleNamespace) -> None:
    response = api.client.post(
        "/analyze",
        json={"audio_path": str(api.wav_path), "top_k": 3},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["backend"] == "synthetic"
    assert payload["clip"]["id"] == "clip"
    assert len(payload["top_concepts"]) == 3
    distances = [item["distance"] for item in payload["top_concepts"]]
    assert np.all(np.diff(distances) >= -1e-12)
    assert [item["rank"] for item in payload["top_concepts"]] == [0, 1, 2]
    for item in payload["top_concepts"]:
        assert 0.0 <= item["probability"] <= 1.0
        assert 0.0 < item["strength"] <= 1.0
    assert 0.0 <= payload["entropy_bits"] <= np.log2(N_CONCEPTS)


def test_analyze_upload_matches_the_path_based_result(api: SimpleNamespace) -> None:
    path_response = api.client.post("/analyze", json={"audio_path": str(api.wav_path), "top_k": 3})
    upload_response = api.client.post(
        "/analyze/upload",
        files={"file": ("clip.wav", api.wav_path.read_bytes(), "audio/wav")},
        data={"top_k": "3"},
    )

    assert upload_response.status_code == 200
    upload_payload = upload_response.json()
    assert len(upload_payload["top_concepts"]) == 3
    # Identical audio content must produce an identical concept distribution,
    # even though the uploaded clip has no file path.
    assert [item["concept_id"] for item in upload_payload["top_concepts"]] == [
        item["concept_id"] for item in path_response.json()["top_concepts"]
    ]
    assert [item["distance"] for item in upload_payload["top_concepts"]] == pytest.approx(
        [item["distance"] for item in path_response.json()["top_concepts"]]
    )


# ---------------------------------------------------------------- associate
@pytest.mark.parametrize("method", ["geodesic", "relaxation"])
def test_associate_traces_a_path_to_the_target_concept(api: SimpleNamespace, method: str) -> None:
    target = api.concept_ids[2]
    response = api.client.post(
        "/associate",
        json={
            "audio_path": str(api.wav_path),
            "top_k": 3,
            "target_concept": target,
            "method": method,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["top_concepts"]) == 3
    path = payload["path"]
    assert path["target"] == target
    assert path["method"] == method
    assert path["length"] >= 0.0
    assert path["baseline_length"] is not None
    points = np.asarray(path["points"], dtype=np.float64)
    assert points.ndim == 2
    assert points.shape[1] == N_CONCEPTS
    assert np.allclose(points.sum(axis=1), 1.0, atol=1e-6)
    assert payload["directionality"]["distance"] > 0.0
    assert 0.0 <= payload["drift_angle"]["angle_rad"] <= np.pi


def test_geodesic_endpoint_returns_a_discretised_path(api: SimpleNamespace) -> None:
    response = api.client.post(
        "/geometry/geodesic",
        json={"audio_path": str(api.wav_path), "concept_id": api.concept_ids[0], "num_points": 9},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["concept_id"] == api.concept_ids[0]
    assert len(payload["points"]) == 9
    assert np.allclose(np.sum(payload["points"], axis=1), 1.0, atol=1e-6)


# ----------------------------------------------------------------- holonomy
def test_holonomy_endpoint_is_gauss_bonnet_consistent(api: SimpleNamespace) -> None:
    response = api.client.post(
        "/geometry/holonomy",
        json={"concepts": api.concept_ids[:3], "stability_samples": 8},
    )

    assert response.status_code == 200
    payload = response.json()
    holonomy = payload["holonomy"]
    assert payload["gauss_bonnet_consistent"] is True
    assert holonomy["concepts"] == api.concept_ids[:3]
    assert holonomy["area"] > 0.0
    assert holonomy["gauss_bonnet_relative_error"] < 1e-6
    assert holonomy["transport_angle_rad"] == pytest.approx(holonomy["spherical_excess_rad"], abs=1e-8)
    assert payload["geometry"]["curvature"] == pytest.approx(0.25)
    stability = payload["stability"]
    assert stability["n_samples"] == 8
    for key in ("angle_mean", "angle_std", "curvature_ratio_mean", "curvature_ratio_std", "anomaly"):
        assert np.isfinite(stability[key])


# -------------------------------------------------------------- error paths
def test_unknown_target_concept_returns_400(api: SimpleNamespace) -> None:
    response = api.client.post(
        "/associate",
        json={"audio_path": str(api.wav_path), "top_k": 3, "target_concept": "not-a-concept"},
    )

    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "ConfigError"
    assert "unknown concept" in payload["detail"]


def test_missing_audio_path_returns_400(api: SimpleNamespace) -> None:
    response = api.client.post(
        "/analyze",
        json={"audio_path": str(api.tmp_dir / "does-not-exist.wav"), "top_k": 3},
    )

    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "DataError"
    assert "audio file not found" in payload["detail"]


def test_invalid_upload_bytes_return_400(api: SimpleNamespace) -> None:
    response = api.client.post(
        "/analyze/upload",
        files={"file": ("broken.wav", b"this is not an audio file", "audio/wav")},
    )

    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "DataError"
    assert "could not decode uploaded audio" in payload["detail"]


def test_request_validation_rejects_bad_payloads(api: SimpleNamespace) -> None:
    # top_k is constrained by the request schema.
    assert api.client.post("/analyze", json={"audio_path": str(api.wav_path), "top_k": 0}).status_code == 422
    # holonomy requires exactly three concepts (schema enforces the length too).
    assert api.client.post("/geometry/holonomy", json={"concepts": api.concept_ids[:2]}).status_code == 422
