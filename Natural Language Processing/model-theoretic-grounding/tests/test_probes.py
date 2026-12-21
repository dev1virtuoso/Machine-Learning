"""Feature extraction, probe heads, training and bundle persistence."""

from __future__ import annotations

import numpy as np
import pytest

from mtg.backends.hash import HashBackend
from mtg.probes.bundle import VERITY_LABELS, ProbeBundle
from mtg.probes.extract import pool_sentence, pool_span
from mtg.probes.heads import DenotationHead, TypeHead, VerityHead
from mtg.probes.train import ProbeTrainConfig, train_probes


def test_extract_shapes(tiny_bundle):
    features = tiny_bundle["features"]
    assert features.feat.ndim == 2
    assert features.feat.shape[1] == features.feature_dim
    assert features.feat.shape[0] == len(features.row_item)
    assert set(np.unique(features.row_kind)) <= {0, 1}
    assert features.stats["items"] == len(tiny_bundle["items"])


def test_pooling_helpers(tiny_bundle):
    backend = tiny_bundle["backend"]
    encoded = backend.encode(["Anna runs."])[0]
    vector = pool_span(encoded, 0, 4, [0])
    assert vector is not None and vector.shape == (backend.hidden_size,)
    sentence = pool_sentence(encoded, [0])
    assert sentence.shape == (backend.hidden_size,)


def test_heads_have_few_parameters():
    dim = 896
    type_head = TypeHead(dim, 7, hidden=256)
    verity_head = VerityHead(dim, 3, hidden=256)
    denotation_head = DenotationHead(dim, 64, embed_dim=64)
    total = sum(
        sum(p.numel() for p in head.parameters())
        for head in (type_head, verity_head, denotation_head)
    )
    assert total < 1_000_000, total


def test_trained_bundle_under_budget(tiny_bundle):
    bundle = tiny_bundle["bundle"]
    assert bundle.n_params() < 1_000_000
    assert bundle.feature_dim == tiny_bundle["features"].feature_dim


def test_bundle_predictions(tiny_bundle):
    bundle = tiny_bundle["bundle"]
    dim = bundle.feature_dim
    vector = np.zeros((1, dim), dtype=np.float32)
    type_prediction = bundle.predict_type(vector)
    assert type_prediction["label"] in bundle.type_classes
    assert 0.0 <= type_prediction["confidence"] <= 1.0
    verity = bundle.predict_verity(vector)
    assert verity["label"] in VERITY_LABELS
    assert 0.0 <= verity["p_true"] <= 1.0
    ranked = bundle.score_symbols(vector, ["anna", "ben", "run"])
    assert {entry["symbol"] for entry in ranked} == {"anna", "ben", "run"}


def test_bundle_save_load_roundtrip(tiny_bundle, tmp_path):
    bundle = tiny_bundle["bundle"]
    directory = bundle.save(tmp_path / "bundle")
    restored = ProbeBundle.load(directory)
    assert restored.n_params() == bundle.n_params()
    assert restored.symbol_vocab == bundle.symbol_vocab
    assert restored.type_classes == bundle.type_classes
    vector = np.random.default_rng(0).normal(size=(1, bundle.feature_dim)).astype(np.float32)
    assert restored.predict_type(vector)["label"] == bundle.predict_type(vector)["label"]


def test_feature_dim_mismatch_is_rejected(tiny_bundle, lexicon):
    from mtg.grounding import Grounder

    with pytest.raises(ValueError):
        Grounder(
            lexicon,
            backend=HashBackend(hidden_size=32),
            bundle=tiny_bundle["bundle"],
        )


def test_training_is_reproducible(tiny_bundle, tmp_path):
    features = tiny_bundle["features"]
    config = ProbeTrainConfig(epochs=6, hidden=32, embed_dim=8, seed=0)
    first, _ = train_probes(features, tmp_path / "a", config)
    second, _ = train_probes(features, tmp_path / "b", config)
    assert first.n_params() == second.n_params()
    vector = np.ones((1, features.feature_dim), dtype=np.float32)
    assert first.predict_type(vector)["label"] == second.predict_type(vector)["label"]
