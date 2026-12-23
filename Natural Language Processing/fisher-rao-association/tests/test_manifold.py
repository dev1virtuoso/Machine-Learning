"""Integration tests for :class:`AssociationSpace` on the synthetic backend.

These tests exercise the *whole* measurement pipeline -- synthetic encoder,
temperature calibration, prototype anchors, Fisher-Rao distances, association
ranking, geodesic / Euclidean / relaxation paths, holonomy, and state
persistence -- without a network connection and without any model weights.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from frad.config import AppConfig
from frad.errors import ConfigError, GeometryError
from frad.manifold.space import AssociationSpace
from frad.models.concepts import Concept, ConceptSet
from frad.types import AudioClip

N_CONCEPTS = 6
N_PER_CONCEPT = 3
SAMPLE_RATE = 16000
GEODESIC_POINTS = 17
STRENGTH_TEMPERATURE = 0.25


def _config() -> AppConfig:
    """Synthetic, CPU-only configuration (no weights, no downloads)."""
    return AppConfig.model_validate(
        {
            "backend": {
                "name": "synthetic",
                "device": "cpu",
                "target_sample_rate": SAMPLE_RATE,
                "max_audio_seconds": 2.0,
                "synthetic_dim": 16,
                "synthetic_noise": 2.0,
                "synthetic_separation": 1.0,
                "synthetic_sigma": 3.0,
            },
            "geometry": {
                "anchor_mode": "prototype",
                "calibration": "temperature",
                "baseline": "euclidean",
                "geodesic_points": GEODESIC_POINTS,
                "strength_temperature": STRENGTH_TEMPERATURE,
                "floor": 1e-8,
            },
            "experiment": {"n_trials": 30, "bootstrap_samples": 50, "latency_repeats": 10},
            "seed": 2024,
        }
    )


def _concepts() -> ConceptSet:
    return ConceptSet.from_concepts(
        [Concept(id=f"c{i}", label=f"concept {i}", category="test") for i in range(N_CONCEPTS)],
        name="manifold-test",
    )


def _make_clips(rng: np.random.Generator) -> tuple[list[AudioClip], list[str]]:
    clips: list[AudioClip] = []
    labels: list[str] = []
    for repetition in range(N_PER_CONCEPT):
        for concept_id in _concepts().ids:
            waveform = rng.normal(scale=0.1, size=SAMPLE_RATE // 50).astype(np.float32)
            clips.append(
                AudioClip.from_array(
                    waveform,
                    SAMPLE_RATE,
                    id=f"{concept_id}-{repetition:02d}",
                    label=concept_id,
                    metadata={"concept_id": concept_id},
                )
            )
            labels.append(concept_id)
    return clips, labels


@pytest.fixture(scope="module")
def bundle() -> SimpleNamespace:
    """One fitted space shared by the read-only tests in this module."""
    concepts = _concepts()
    config = _config()
    space = AssociationSpace.from_parts(config, concepts, prepare=True)
    rng = np.random.default_rng(20240517)
    clips, labels = _make_clips(rng)
    report = space.fit(clips, labels)
    return SimpleNamespace(
        space=space,
        config=config,
        concepts=concepts,
        clips=clips,
        labels=labels,
        report=report,
    )


# ------------------------------------------------------------------------ fit
def test_fit_produces_calibrated_anchors_and_a_prior(bundle: SimpleNamespace) -> None:
    report = bundle.report
    space = bundle.space

    assert report.backend == "synthetic"
    assert report.n_concepts == N_CONCEPTS
    assert report.n_train == len(bundle.clips)
    assert report.temperature > 0.0
    assert report.anchor_mode == "prototype"

    assert space.anchors.shape == (N_CONCEPTS, N_CONCEPTS)
    assert np.allclose(space.anchors.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(space.anchors >= 0.0)
    assert space.prior.shape == (N_CONCEPTS,)
    assert space.prior.sum() == pytest.approx(1.0)

    q = space.q(bundle.clips)
    assert q.shape == (len(bundle.clips), N_CONCEPTS)
    assert np.allclose(q.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(q > 0.0)


# ------------------------------------------------------------------ distances
def test_distance_variants_have_consistent_shapes(bundle: SimpleNamespace) -> None:
    space = bundle.space
    n_clips = len(bundle.clips)

    for metric in ("fisher", "euclidean", "chordal"):
        matrix = space.distances(bundle.clips, metric=metric)
        assert matrix.shape == (n_clips, N_CONCEPTS)
        assert np.all(np.isfinite(matrix))
        assert np.all(matrix >= 0.0)

    # The synthetic backend exposes embeddings, so the embedding baseline works;
    # backends without a shared text space raise GeometryError instead.
    try:
        embedding = space.distances(bundle.clips, metric="embedding")
    except GeometryError:
        pass
    else:
        assert embedding.shape == (n_clips, N_CONCEPTS)
        assert np.all(np.isfinite(embedding))

    with pytest.raises(ConfigError):
        space.distances(bundle.clips, metric="not-a-metric")


def test_anchors_place_own_concepts_nearer_than_others(bundle: SimpleNamespace) -> None:
    space = bundle.space
    distances = space.distances(bundle.clips, metric="fisher")
    index = space.model.index

    own = np.array([distances[row, index[label]] for row, label in enumerate(bundle.labels)])
    other = np.mean(
        [
            np.mean([distances[row, index[other_id]] for other_id in space.concept_ids if other_id != label])
            for row, label in enumerate(bundle.labels)
        ]
    )
    assert own.mean() < other


# ------------------------------------------------------------------- ranking
def test_associate_returns_a_sorted_ranking(bundle: SimpleNamespace) -> None:
    space = bundle.space
    for clip in bundle.clips[:6]:
        scores = space.associate(clip, top_k=5)

        assert 1 <= len(scores) <= 5
        assert [score.rank for score in scores] == list(range(len(scores)))
        assert len({score.concept_id for score in scores}) == len(scores)
        distances = np.array([score.distance for score in scores])
        assert np.all(np.diff(distances) >= -1e-12)
        for score in scores:
            assert score.strength == pytest.approx(
                np.exp(-score.distance / STRENGTH_TEMPERATURE)
            )
            assert 0.0 <= score.probability <= 1.0
            assert 0.0 < score.strength <= 1.0

    # Exclusion keeps the ranking sorted and drops the excluded concept; ranks
    # are positions in the full ordering, so they need not start at zero.
    excluded = space.concept_ids[0]
    scores = space.associate(bundle.clips[0], top_k=3, exclude=[excluded])
    assert excluded not in {score.concept_id for score in scores}
    ranks = [score.rank for score in scores]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ranks)
    assert np.all(np.diff([score.distance for score in scores]) >= -1e-12)


# --------------------------------------------------------------------- paths
def test_geodesic_euclidean_and_chordal_paths_have_matching_endpoints(bundle: SimpleNamespace) -> None:
    space = bundle.space
    clip = bundle.clips[0]
    target = bundle.labels[0]
    q_start = space.q_one(clip)
    q_target = space.anchor_for(target)

    for method in ("geodesic", "euclidean", "chordal"):
        path = space.association_path(clip, target, method=method)

        assert path.method == method
        assert path.points.shape == (GEODESIC_POINTS, N_CONCEPTS)
        assert np.allclose(path.points.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(path.points >= 0.0)
        assert np.allclose(path.start, q_start, atol=1e-9)
        assert np.allclose(path.end, q_target, atol=1e-8)
        assert np.isfinite(path.length) and path.length >= 0.0
        assert path.baseline_length is not None and np.isfinite(path.baseline_length)
        assert path.source_id == clip.id
        assert path.target == target


def test_relaxation_path_starts_at_q0_and_relaxes_to_the_target(bundle: SimpleNamespace) -> None:
    space = bundle.space
    clip = bundle.clips[0]
    target = bundle.labels[0]
    q_start = space.q_one(clip)
    q_target = space.anchor_for(target)

    path = space.association_path(clip, target, method="relaxation")

    assert path.method == "relaxation"
    assert path.points.shape[0] >= 2
    assert path.points.shape[1] == N_CONCEPTS
    assert np.allclose(path.points.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(path.start, q_start, atol=1e-12)
    assert space.geometry.distance(path.end, q_target) < 1e-3
    assert path.metadata["converged"] is True
    assert path.metadata["final_kl"] < 1e-6
    assert 0.0 <= path.metadata["drift_angle"] <= np.pi
    assert np.isfinite(path.length) and path.length >= 0.0

    with pytest.raises(ConfigError):
        space.association_path(clip, "does-not-exist")


# ------------------------------------------------------------------- holonomy
def test_holonomy_is_gauss_bonnet_consistent(bundle: SimpleNamespace) -> None:
    space = bundle.space
    concept_ids = space.concept_ids[:3]

    report = space.holonomy(concept_ids)

    assert report.concept_ids == tuple(concept_ids)
    assert report.area > 0.0
    assert report.gauss_bonnet_relative_error < 1e-6
    assert report.metadata["theory_curvature"] == pytest.approx(0.25)
    assert report.metadata["curvature_estimate"] == pytest.approx(0.25, rel=1e-6)
    assert abs(report.transport_angle_rad) == pytest.approx(abs(report.spherical_excess_rad), abs=1e-9)

    with pytest.raises(ConfigError):
        space.holonomy(concept_ids[:2])


def test_holonomy_stability_returns_finite_statistics(bundle: SimpleNamespace) -> None:
    space = bundle.space
    stats = space.holonomy_stability(space.concept_ids[:3], n_samples=8)

    assert stats["n_samples"] == 8
    for key in ("angle_mean", "angle_std", "curvature_ratio_mean", "curvature_ratio_std", "anomaly"):
        assert np.isfinite(stats[key])
    assert stats["curvature_ratio_mean"] == pytest.approx(0.25, rel=1e-3)


# ------------------------------------------------------- directionality/drift
def test_directionality_path_surprise_and_drift_are_finite(bundle: SimpleNamespace) -> None:
    space = bundle.space
    clip = bundle.clips[0]
    target = bundle.labels[0]

    direction = space.directionality(clip, target)
    assert np.isfinite(direction.value)
    assert np.isfinite(direction.potential_source)
    assert np.isfinite(direction.potential_target)
    assert direction.distance > 0.0

    path = space.association_path(clip, target, method="geodesic")
    surprise = space.path_surprise(path)
    assert np.isfinite(surprise)

    drift = space.drift_angle(clip, target)
    assert 0.0 <= drift["angle_rad"] <= np.pi
    assert -1.0 <= drift["cosine"] <= 1.0


# --------------------------------------------------------------------- state
def test_save_and_load_state_roundtrip(bundle: SimpleNamespace, tmp_path) -> None:
    space = bundle.space
    state_path = space.save_state(tmp_path / "nested" / "state.npz")
    assert state_path.is_file()

    restored = AssociationSpace.from_parts(bundle.config, bundle.concepts, prepare=True)
    restored.load_state(state_path)

    assert restored.concept_ids == space.concept_ids
    assert np.allclose(restored.anchors, space.anchors, atol=1e-12)
    assert np.allclose(restored.prior, space.prior, atol=1e-12)
    assert restored.temperature == pytest.approx(space.temperature)

    # A state file from a different vocabulary must be rejected.
    other_concepts = ConceptSet.from_concepts(
        [Concept(id=f"x{i}", label=f"other {i}") for i in range(N_CONCEPTS)],
        name="other",
    )
    other_space = AssociationSpace.from_parts(bundle.config, other_concepts, prepare=True)
    with pytest.raises(ConfigError):
        other_space.load_state(state_path)

    with pytest.raises(ConfigError):
        restored.load_state(tmp_path / "missing-state.npz")
