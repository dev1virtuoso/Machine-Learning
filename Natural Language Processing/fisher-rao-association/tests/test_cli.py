"""In-process CLI tests for ``frad.cli.main``.

Every command is invoked through ``main([...])`` so exit codes, stdout and the
JSON output contract are tested exactly as a user would see them.  The
configuration uses the synthetic backend and a tiny in-memory vocabulary, so no
model weights or network access are involved.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

from frad.cli import main

N_CONCEPTS = 5
SAMPLE_RATE = 16000


def _write_concepts(path) -> None:
    payload = {
        "name": "cli-test",
        "prompt_templates": ["the sound of {label}", "{label}"],
        "concepts": [
            {
                "id": f"c{i}",
                "label": f"concept {i}",
                "category": "test",
                "description": f"synthetic test concept {i}",
            }
            for i in range(N_CONCEPTS)
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_wav(path) -> None:
    timeline = np.arange(SAMPLE_RATE // 2, dtype=np.float64) / SAMPLE_RATE
    waveform = (0.3 * np.sin(2.0 * np.pi * 440.0 * timeline)).astype(np.float32)
    sf.write(path, waveform, SAMPLE_RATE)


def _write_config(path, concepts_path) -> None:
    payload = {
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
        "experiment": {
            "n_trials": 30,
            "n_distractors": 2,
            "bootstrap_samples": 50,
            "seed": 3,
            "latency_repeats": 10,
        },
        "log_level": "WARNING",
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


@pytest.fixture(scope="module")
def cli_env(tmp_path_factory) -> SimpleNamespace:
    tmp_dir = tmp_path_factory.mktemp("cli")
    concepts_path = tmp_dir / "concepts.yaml"
    wav_path = tmp_dir / "clip.wav"
    config_path = tmp_dir / "config.yaml"
    _write_concepts(concepts_path)
    _write_wav(wav_path)
    _write_config(config_path, concepts_path)
    return SimpleNamespace(
        tmp_dir=tmp_dir,
        concepts_path=concepts_path,
        wav_path=wav_path,
        config_path=config_path,
        concept_ids=[f"c{i}" for i in range(N_CONCEPTS)],
    )


def _run(capsys, argv: list[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --------------------------------------------------------------------- info
def test_info_prints_configuration_and_backend_status(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(capsys, ["info"])

    assert code == 0
    assert "FRAD" in out
    assert "backend: synthetic" in out
    assert "backends:" in out
    assert "synthetic" in out


def test_info_json_is_machine_readable(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(capsys, ["info", "--json"])

    assert code == 0
    payload = json.loads(out)
    assert payload["version"]
    assert payload["config"]["backend"]["name"] == "synthetic"
    assert payload["backends"]["synthetic"]["available"] is True
    assert "geometry" in payload["config"]


# ----------------------------------------------------------------- concepts
def test_concepts_lists_the_vocabulary(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(capsys, ["concepts", "--config", str(cli_env.config_path)])

    assert code == 0
    for concept_id in cli_env.concept_ids:
        assert concept_id in out
    assert "concepts, fingerprint" in out


def test_concepts_json_matches_the_concept_set(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(
        capsys, ["concepts", "--config", str(cli_env.config_path), "--json"]
    )

    assert code == 0
    payload = json.loads(out)
    assert payload["n_concepts"] == N_CONCEPTS
    assert [concept["id"] for concept in payload["concepts"]] == cli_env.concept_ids


# ------------------------------------------------------------------ analyze
def test_analyze_runs_on_a_generated_wav(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(
        capsys,
        [
            "analyze",
            "--config",
            str(cli_env.config_path),
            "--audio",
            str(cli_env.wav_path),
            "--top",
            "3",
        ],
    )

    assert code == 0
    assert "clip:" in out
    assert "backend: synthetic" in out
    assert "rank" in out
    assert "concept" in out


def test_analyze_json_reports_a_normalised_distribution(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(
        capsys,
        [
            "analyze",
            "--config",
            str(cli_env.config_path),
            "--audio",
            str(cli_env.wav_path),
            "--top",
            "3",
            "--json",
        ],
    )

    assert code == 0
    payload = json.loads(out)
    assert payload["backend"] == "synthetic"
    assert len(payload["top_concepts"]) == 3
    assert [item["rank"] for item in payload["top_concepts"]] == [0, 1, 2]
    assert len(payload["distribution"]) == N_CONCEPTS
    probabilities = np.array([row["p"] for row in payload["distribution"]])
    assert probabilities.sum() == pytest.approx(1.0)
    assert np.all(probabilities >= 0.0)


# ------------------------------------------------------------------- doctor
def test_doctor_exit_code_matches_its_json_report(capsys, cli_env: SimpleNamespace) -> None:
    code, out, _ = _run(capsys, ["doctor", "--config", str(cli_env.config_path)])

    assert code in (0, 1)
    assert "overall:" in out

    json_code, json_out, _ = _run(
        capsys, ["doctor", "--config", str(cli_env.config_path), "--json"]
    )
    report = json.loads(json_out)
    assert json_code == (0 if report["ok"] else 1)
    names = {check["name"] for check in report["checks"]}
    assert {"python", "concepts", "backend:synthetic"} <= names
    assert all(isinstance(check["ok"], bool) for check in report["checks"])


# --------------------------------------------------------------------- demo
def test_demo_runs_the_fast_synthetic_path(capsys, cli_env: SimpleNamespace) -> None:
    out_dir = cli_env.tmp_dir / "demo-artifacts"
    code, out, _ = _run(capsys, ["demo", "--config", str(cli_env.config_path), "--out", str(out_dir)])

    assert code == 0
    assert "FRAD demo" in out
    assert "verdict:" in out
    assert "accuracy:" in out
    assert "holonomy curvature ratio:" in out

    written = {path.name for path in out_dir.iterdir()}
    assert {"demo.json", "demo.md", "demo_trials.csv"} <= written
    payload = json.loads((out_dir / "demo.json").read_text(encoding="utf-8"))
    assert "verdict" in payload
    assert "primary" in payload
