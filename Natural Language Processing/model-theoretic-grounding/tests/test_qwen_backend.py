"""Integration test for the real Qwen backend.

Skipped unless ``MTG_TEST_QWEN=1`` and the model is already cached, because it
loads ~500M parameters. Run it explicitly with::

    MTG_TEST_QWEN=1 pytest tests/test_qwen_backend.py -m slow

This is the test that proves the encoder path works on a real model rather than
the deterministic hash backend.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mtg.config import Config

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[1]


def _skip_unless_enabled() -> None:
    if os.environ.get("MTG_TEST_QWEN") != "1":
        pytest.skip("set MTG_TEST_QWEN=1 to run the real-model integration test")


@pytest.fixture(scope="module")
def backend():
    _skip_unless_enabled()
    from mtg.backends.qwen import QwenBackend

    config = Config.load(REPO_ROOT / "configs" / "qwen-0.5b.yaml")
    return QwenBackend(
        model_id=str(config.get("backend.model_id")),
        device=str(config.get("backend.device", "auto")),
        dtype="float32",
        layers=[int(x) for x in config.get("backend.layers", [12, 24])],
        max_length=int(config.get("backend.max_length", 512)),
        cache_dir=str(config.get("backend.cache_dir", ".cache/hf")),
    )


def test_hidden_states_and_offsets(backend):
    encoded = backend.encode(["Every man runs in the garden."])[0]
    assert encoded.n_tokens >= 6
    assert encoded.hidden
    for matrix in encoded.hidden.values():
        assert matrix.shape == (encoded.n_tokens, backend.hidden_size)
    start, end = encoded.token_span_for_chars(0, 5)
    assert end > start


def test_generation_roundtrip(backend):
    outputs = backend.generate(["Reply with one short sentence."], max_new_tokens=16)
    assert outputs and isinstance(outputs[0], str)


def test_reference_probe_bundle_is_compatible(backend):
    from mtg.probes.bundle import ProbeBundle

    probes = REPO_ROOT / "artifacts" / "probes"
    if not (probes / "probe_bundle.json").exists():
        pytest.skip("reference probe bundle not trained")
    bundle = ProbeBundle.load(probes)
    assert bundle.feature_dim == backend.hidden_size * len(bundle.layers)


def test_grounding_with_real_model(backend):
    import json

    from mtg import load_lexicon
    from mtg.app import GroundingSystem
    from mtg.probes.bundle import ProbeBundle
    from mtg.worlds import World

    probes = REPO_ROOT / "artifacts" / "probes"
    if not (probes / "probe_bundle.json").exists():
        pytest.skip("reference probe bundle not trained")
    bundle = ProbeBundle.load(probes)
    lexicon = load_lexicon(REPO_ROOT / "configs" / "lexicon" / "core.yaml")
    system = GroundingSystem(lexicon, backend, bundle, Config.load(), worlds=[])
    world = World.from_json(json.loads((REPO_ROOT / "examples" / "world.json").read_text()))
    result = system.ground("Every teacher runs.", world)
    assert result.status in ("supported", "contradicted", "unverifiable")
    assert result.probe
    assert result.spans
