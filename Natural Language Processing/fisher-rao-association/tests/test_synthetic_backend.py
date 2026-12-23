"""Tests for the deterministic synthetic backend and the ConceptModel glue.

The synthetic backend is the reference implementation of the measurement
pipeline: no model download, fully seeded, so every quantity here must be exactly
reproducible.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from frad.config import BackendConfig, GeometryConfig
from frad.errors import CalibrationError, ConfigError
from frad.models.backends.synthetic import SyntheticBackend
from frad.models.concept_model import ConceptModel
from frad.types import AudioClip

N_CONCEPTS = 5
DIM = 8


def _config(**overrides) -> BackendConfig:
    settings = {
        "name": "synthetic",
        "synthetic_dim": DIM,
        "synthetic_noise": 0.8,
        "synthetic_separation": 1.0,
        "synthetic_sigma": 1.5,
    }
    settings.update(overrides)
    return BackendConfig(**settings)


def _make_clips(rng: np.random.Generator, concept_set, n_per_concept: int = 4):
    clips: list[AudioClip] = []
    labels: list[str] = []
    for repetition in range(n_per_concept):
        for concept in concept_set:
            waveform = (0.1 * rng.normal(size=64) + 0.01 * repetition).astype(np.float32)
            clips.append(
                AudioClip.from_array(
                    waveform,
                    sample_rate=16000,
                    id=f"{concept.id}-{repetition}",
                    label=concept.id,
                    metadata={"concept_id": concept.id},
                )
            )
            labels.append(concept.id)
    return clips, labels


@pytest.fixture()
def backend(concept_set) -> SyntheticBackend:
    backend = SyntheticBackend(_config(), seed=7)
    backend.prepare_concepts(concept_set)
    return backend


@pytest.fixture()
def model(concept_set) -> ConceptModel:
    model = ConceptModel(
        SyntheticBackend(_config(), seed=7),
        concept_set,
        geometry=GeometryConfig(floor=1e-8, geodesic_points=9, anchor_mode="prototype"),
    )
    model.prepare()
    return model


@pytest.fixture()
def training_data(rng, concept_set):
    return _make_clips(rng, concept_set)


# --------------------------------------------------------------- backend API
def test_backend_info_and_concept_embeddings(backend, concept_set) -> None:
    assert SyntheticBackend.is_available() == (True, "always available (NumPy only)")
    assert backend.is_loaded
    assert backend.embedding_dim == DIM

    embeddings = backend.concept_embeddings()
    assert embeddings is not None
    assert embeddings.shape == (len(concept_set), DIM)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-12)
    assert backend.embed_text(["rain"]) is None  # not a semantic text model

    info = backend.info()
    assert info.name == "synthetic"
    assert info.loaded
    assert info.embedding_dim == DIM
    assert info.extra["kind"] == "simulator"
    assert info.extra["dim"] == DIM


def test_embeddings_are_deterministic_for_the_same_clip(backend, concept_set, training_data) -> None:
    clips, _ = training_data

    first = backend.embed_audio(clips)
    second = backend.embed_audio(clips)
    assert first.shape == (len(clips), DIM)
    assert np.all(np.isfinite(first))
    assert np.array_equal(first, second)

    # Same waveform + sample rate + concept assignment -> identical embedding,
    # even if the clip id / label bookkeeping differs.
    copy = AudioClip.from_array(
        clips[0].waveform.copy(),
        sample_rate=clips[0].sample_rate,
        id="copy",
        label=clips[0].label,
        metadata={"concept_id": clips[0].label},
    )
    assert np.array_equal(backend.embed_audio([clips[0]]), backend.embed_audio([copy]))

    # Unlabelled clips fall back to a content-hash pseudo-embedding, also stable.
    unlabelled = AudioClip.from_array(clips[0].waveform.copy(), sample_rate=clips[0].sample_rate, id="free")
    assert np.array_equal(backend.embed_audio([unlabelled]), backend.embed_audio([unlabelled]))

    # Distinct content gives distinct embeddings.
    assert not np.array_equal(first[0], first[1])


def test_backend_logits_shapes_and_anchor_geometry(backend, concept_set, training_data) -> None:
    clips, _ = training_data

    logits = backend.concept_logits(clips)
    assert logits.shape == (len(clips), len(concept_set))
    assert np.all(np.isfinite(logits))

    anchors = backend.anchor_logits()
    assert anchors.shape == (len(concept_set), len(concept_set))
    # Anchor logits are negative squared distances: zero on the diagonal, the
    # largest value in each row (self-similarity), symmetric overall.
    assert np.allclose(np.diag(anchors), 0.0, atol=1e-12)
    off_diagonal = ~np.eye(len(concept_set), dtype=bool)
    assert np.all(anchors[off_diagonal] < 0.0)
    assert np.allclose(anchors, anchors.T, atol=1e-12)
    assert np.all(anchors.argmax(axis=1) == np.arange(len(concept_set)))


# ------------------------------------------------------------ ConceptModel
def test_prepare_shapes_probabilities_and_cache(model, concept_set, training_data) -> None:
    clips, _ = training_data

    assert model.prepared is False  # anchors are built lazily
    probabilities = model.q_audio(clips)
    assert probabilities.shape == (len(clips), len(concept_set))
    assert np.all(probabilities > 0.0)  # floored, so log/geodesics stay defined
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert np.array_equal(probabilities, model.q_audio(clips))  # cache is deterministic

    assert np.array_equal(model.q_audio_one(clips[0]), probabilities[0])
    assert model.q_audio([]).shape == (0, len(concept_set))
    assert model.raw_logits(clips).shape == (len(clips), len(concept_set))
    assert model.raw_anchor_logits().shape == (len(concept_set), len(concept_set))

    # The ConceptModel embedding path is exactly the backend embedding path.
    assert np.array_equal(model.embed_audio(clips), model.backend.embed_audio(clips))


def test_anchors_and_prior_have_expected_shapes(model, concept_set) -> None:
    assert model.prepared is False
    anchors = model.anchors  # lazily falls back to text anchors when unfitted
    assert model.prepared is True
    assert anchors.shape == (len(concept_set), len(concept_set))
    assert np.all(anchors >= 0.0)
    assert np.allclose(anchors.sum(axis=1), 1.0, atol=1e-12)

    prior = model.prior
    assert prior.shape == (len(concept_set),)
    assert prior.sum() == pytest.approx(1.0)
    assert np.all(prior > 0.0)


def test_fit_calibrates_builds_prototype_anchors_and_prior(model, concept_set, training_data) -> None:
    clips, labels = training_data
    report = model.fit(clips, labels)

    assert report.backend == "synthetic"
    assert report.n_concepts == len(concept_set)
    assert report.n_train == len(clips)
    assert report.anchor_mode == "prototype"
    assert report.calibration is not None
    assert report.calibration is model.calibration
    assert model.temperature == pytest.approx(report.temperature)

    # Calibration must not make the held-in NLL worse; for this deliberately
    # under-confident head the NLL-optimal temperature reduces it strictly.
    calibration = report.calibration
    assert calibration.nll_after <= calibration.nll_before
    assert calibration.nll_after < calibration.nll_before
    assert calibration.n_samples == len(clips)

    anchors = model.anchors
    assert anchors.shape == (len(concept_set), len(concept_set))
    assert np.all(anchors >= 0.0)
    assert np.allclose(anchors.sum(axis=1), 1.0, atol=1e-12)

    prior = model.prior
    assert prior.shape == (len(concept_set),)
    assert prior.sum() == pytest.approx(1.0)
    assert model.prepared is True

    report_dict = report.to_dict()
    assert report_dict["n_concepts"] == len(concept_set)
    assert len(report_dict["prior"]) == len(concept_set)
    assert report_dict["calibration"]["method"] == "temperature"


def test_fit_without_calibration_uses_native_temperature(model, training_data) -> None:
    clips, labels = training_data
    report = model.fit(clips, labels, calibrate=False)

    assert model.calibration is None
    assert report.calibration is None
    assert report.temperature == pytest.approx(model.backend.default_temperature)
    assert any("calibration disabled" in note for note in report.notes)
    assert model.prepared


def test_anchor_modes(concept_set) -> None:
    onehot_model = ConceptModel(
        SyntheticBackend(_config(), seed=7), concept_set, geometry=GeometryConfig(anchor_mode="onehot")
    )
    onehot_model.prepare()
    onehot = onehot_model.build_anchors()
    assert onehot.shape == (len(concept_set), len(concept_set))
    assert np.allclose(onehot.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(onehot.argmax(axis=1) == np.arange(len(concept_set)))
    assert np.all(onehot[np.arange(len(concept_set)), np.arange(len(concept_set))] > 0.95)

    text_model = ConceptModel(
        SyntheticBackend(_config(), seed=7), concept_set, geometry=GeometryConfig(anchor_mode="text")
    )
    text_model.prepare()
    text = text_model.build_anchors()
    assert text.shape == (len(concept_set), len(concept_set))
    assert np.array_equal(text, text_model.text_anchors())

    # Invalid anchor modes are rejected by the typed config itself...
    with pytest.raises(ValidationError):
        GeometryConfig(anchor_mode="nonsense")
    # ...and by the model-side guard when the config object is constructed
    # without validation.
    invalid_geometry = GeometryConfig.model_construct(anchor_mode="nonsense")
    bad_model = ConceptModel(SyntheticBackend(_config(), seed=7), concept_set, geometry=invalid_geometry)
    bad_model.prepare()
    with pytest.raises(ConfigError, match="unknown anchor_mode"):
        bad_model.build_anchors()


def test_model_rejects_bad_fit_inputs(model, training_data) -> None:
    clips, labels = training_data

    with pytest.raises(CalibrationError, match="different lengths"):
        model.fit(clips, labels[:-1])
    with pytest.raises(ConfigError, match="not in concept set"):
        model.fit(clips, ["bogus"] * len(clips), calibrate=False)
    with pytest.raises(ValueError, match="temperature must be positive"):
        model.set_temperature(0.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        model.set_temperature(-1.0)


def test_info_reports_geometry_state(model, concept_set) -> None:
    info = model.info()
    assert info["backend"]["name"] == "synthetic"
    assert info["concepts"]["n_concepts"] == len(concept_set)
    assert info["concepts"]["fingerprint"] == concept_set.fingerprint()
    assert info["geometry"]["calibrated"] is False
    assert info["geometry"]["anchors_ready"] is False
    assert info["geometry"]["anchor_mode"] == "prototype"


# Regression test for the 2026-12 q-cache key bug (metadata was ignored).
def test_q_audio_distinguishes_identical_audio_with_different_concept_ids(model, concept_set) -> None:
    waveform = np.linspace(-0.2, 0.2, 64, dtype=np.float32)
    first = AudioClip.from_array(waveform.copy(), 16000, id="first", label="rain", metadata={"concept_id": "rain"})
    second = AudioClip.from_array(
        waveform.copy(), 16000, id="second", label="engine", metadata={"concept_id": "engine"}
    )
    assert first.fingerprint() == second.fingerprint()
    # The backend itself does distinguish them...
    assert not np.allclose(model.raw_logits([first]), model.raw_logits([second]))
    # ...but the model cache must not merge them.
    q_first = model.q_audio([first])[0]
    q_second = model.q_audio([second])[0]
    assert not np.allclose(q_first, q_second)
    expected_second = model.q_from_logits(model.raw_logits([second]))[0]
    assert np.allclose(q_second, expected_second, atol=1e-12)
