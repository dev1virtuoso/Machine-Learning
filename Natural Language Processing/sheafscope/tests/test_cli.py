"""Integration tests for the ``sheafscope`` command line interface.

The CLI is exercised through :func:`sheafscope.runtime.cli.main` (no subprocess)
with the deterministic synthetic backend, so no model download or network access
is required.
"""

from __future__ import annotations

import json

import pytest

from sheafscope.runtime.cli import main

LEVELS = {"coherent", "watch", "incoherent"}


@pytest.fixture(autouse=True)
def _synthetic_backend_env(monkeypatch):
    """Make the env-derived default backend the synthetic one (fast + offline)."""
    monkeypatch.setenv("SHEAFSCOPE_BACKEND", "synthetic")


def test_version(capsys):
    assert main(["version"]) == 0
    out = capsys.readouterr().out
    assert "sheafscope" in out
    assert "numpy" in out


def test_doctor_no_demo_json(capsys, monkeypatch):
    # The doctor imports torch to report device availability.  That third-party
    # probe takes seconds (and spikes under load) without exercising any
    # SheafScope logic, so stub only the environment probe -- the CLI flow, the
    # backend build and the JSON contract are still the real thing.
    import sheafscope.runtime.doctor as doctor_module

    monkeypatch.setattr(
        doctor_module, "_torch_info", lambda: {"installed": False, "importable": False}
    )
    monkeypatch.setattr(
        doctor_module, "_transformers_info", lambda: {"installed": False, "importable": False}
    )
    assert main(["doctor", "--no-demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["backend"]["loaded"] is True
    assert payload["backend"]["info"]["name"] == "synthetic"
    assert payload["demo"]["requested"] is False


def test_detect_json(capsys):
    rc = main(
        ["detect", "--backend", "synthetic", "--prompt", "What is 2+2?", "--response", "4", "--json"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert 0.0 <= report["score"] <= 1.0
    assert report["level"] in LEVELS
    assert report["schema_version"]
    assert "layers" in report


def test_detect_rejects_missing_inputs(capsys):
    # Neither --prompt/--response nor --input: a usage error (exit code 2).
    assert main(["detect", "--backend", "synthetic", "--json"]) == 2
    err = capsys.readouterr().err
    assert "sheafscope: error" in err
