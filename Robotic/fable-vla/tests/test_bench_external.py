"""Tests for the external-method contract and the honest not-run path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fable.bench.external import (
    BUILTIN_MANIFESTS,
    ExternalManifest,
    ExternalMethod,
    ExternalMethodStub,
    NotRunError,
    as_method,
    builtin_manifests,
    load_manifests,
    register_external,
    validate_manifest,
    write_builtin_manifests,
)
from fable.bench.external import REGISTERED_EXTERNALS


def _valid_manifest(**kwargs) -> ExternalManifest:
    base = dict(
        name="method_x",
        status="external-not-run",
        protocol_note=(
            "Run the method's code on benchmarks/semantic_conflict.yaml with the rigid protocol "
            "(24 episodes/task x 3 seeds) and report per-family success with 95% CIs."
        ),
        notes="test fixture",
    )
    base.update(kwargs)
    return ExternalManifest(**base)


def test_builtin_manifests_cover_the_literature_and_are_honestly_not_run():
    manifests = builtin_manifests()
    assert set(manifests) == {"clare", "dmpel", "skillscrafter", "seq_lora", "lerobot_smolvla"}
    assert set(BUILTIN_MANIFESTS) == set(manifests)
    for name, manifest in manifests.items():
        assert manifest.status == "external-not-run", name
        assert validate_manifest(manifest) == [], f"{name}: {validate_manifest(manifest)}"
        assert "episode" in manifest.protocol_note.lower()
        # no guessed URLs: every non-empty URL must be http(s)
        for url in (manifest.paper_url, manifest.code_url):
            assert not url or url.startswith(("http://", "https://"))
    # the sequential-LoRA entry must point at the internal equivalent, not invent a number
    assert "fixed_lora_16" in manifests["seq_lora"].notes


def test_validate_manifest_rejects_dishonest_or_incomplete_entries():
    assert validate_manifest(_valid_manifest()) == []
    assert validate_manifest(_valid_manifest(name="")) != []
    assert validate_manifest(_valid_manifest(status="maybe")) != []
    assert validate_manifest(_valid_manifest(protocol_note="too short")) != []
    problems = validate_manifest(_valid_manifest(code_url="github.com/nope"))
    assert any("code_url" in p for p in problems)
    dict_form = {
        "name": "dict-form",
        "status": "external-not-run",
        "protocol_note": (
            "Run on the common suite with fixed episode seeds and 24 episodes per task; "
            "report CIs."
        ),
    }
    assert validate_manifest(dict_form) == []


def test_validate_manifest_rejects_wrong_type():
    problems = validate_manifest("not a manifest")  # type: ignore[arg-type]
    assert problems and "ExternalManifest" in problems[0]


def test_as_method_raises_not_run_error_everywhere():
    manifest = _valid_manifest()
    stub = as_method(manifest)
    assert isinstance(stub, ExternalMethodStub)
    assert stub.name == "method_x"
    assert isinstance(ExternalMethodStub, type)
    assert stub.manifest is manifest
    with pytest.raises(NotRunError) as excinfo:
        stub.prepare(suite=None, workdir=Path("/tmp"))
    assert "method_x" in str(excinfo.value)
    assert "not run here" in str(excinfo.value)
    with pytest.raises(NotRunError):
        stub.train_task(task=None, dataset=None)
    with pytest.raises(NotRunError):
        stub.act(images=None, instruction=None)
    with pytest.raises(NotRunError):
        stub.state_dict()
    with pytest.raises(NotRunError):
        stub.load_state_dict({})
    # NotRunError must be a RuntimeError so an outer runner can record it
    assert issubclass(NotRunError, RuntimeError)
    # the stub technically satisfies the protocol (runtime_checkable)
    assert isinstance(stub, ExternalMethod)


def test_as_method_rejects_invalid_manifest():
    with pytest.raises(ValueError):
        as_method(_valid_manifest(name=""))


def test_load_manifests_roundtrip_and_validation(tmp_path):
    paths = write_builtin_manifests(tmp_path / "external")
    assert len(paths) == 5
    manifests = load_manifests(tmp_path / "external")
    assert set(manifests) == set(BUILTIN_MANIFESTS)
    assert load_manifests(paths[0])["clare"].status == "external-not-run"

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "bad.json").write_text(
        json.dumps({"name": "bad", "status": "run", "protocol_note": ""}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_manifests(bad_dir)


def test_register_external():
    REGISTERED_EXTERNALS.pop("registered_method", None)
    manifest = _valid_manifest(name="registered_method")
    registered = register_external(manifest)
    assert registered.name == "registered_method"
    assert "registered_method" in REGISTERED_EXTERNALS
    with pytest.raises(ValueError):
        register_external(_valid_manifest(name=""))

    # dict input is accepted as well
    registered = register_external({"name": "from_dict", "status": "internal", "protocol_note": "Same common benchmark protocol, run by the harness."})
    assert registered.name == "from_dict"
