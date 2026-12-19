"""Tests for :mod:`sheafscope.backends.probe` -- from hidden states to stalk vectors.

A ``HiddenStateBatch`` is built by hand so nothing here touches a model.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sheafscope.backends.probe import (
    answer_span,
    build_stalks,
    fit_projection,
    normalize_rows,
    stack_layer_vectors,
    tail_span,
)
from sheafscope.core.errors import NumericalError
from sheafscope.core.types import HiddenStateBatch

TEXT = "hello world foo bar"
TOKENS = ["<s>", "hello", "world", "foo", "bar"]
OFFSETS = np.array([[0, 0], [0, 5], [6, 11], [12, 15], [16, 19]])


def _batch(seed: int = 0) -> HiddenStateBatch:
    rng = np.random.default_rng(seed)
    layers = {1: rng.standard_normal((5, 8)), 2: rng.standard_normal((5, 8))}
    return HiddenStateBatch(text=TEXT, tokens=TOKENS, offsets=OFFSETS.copy(), layers=layers, model="synthetic")


class TestFitProjection:
    def test_pca_shapes_quality_and_orthonormal_rows(self):
        rng = np.random.default_rng(0)
        vectors = rng.standard_normal((20, 16))
        proj = fit_projection(vectors, 4, method="pca")
        assert proj.input_dim == 16
        assert proj.output_dim == 4
        assert proj.matrix.shape == (4, 16)
        assert proj.mean.shape == (16,)
        assert 0.0 < proj.quality <= 1.0
        assert_allclose(proj.matrix @ proj.matrix.T, np.eye(4), atol=1e-12)
        assert proj.jl_bound is None
        assert proj.to_dict()["method"] == "pca"

    def test_jl_projection_and_identity_projection(self):
        rng = np.random.default_rng(1)
        vectors = rng.standard_normal((20, 16))
        jl = fit_projection(vectors, 5, method="jl", seed=3)
        assert jl.matrix.shape == (5, 16)
        assert jl.method == "jl"
        assert jl.quality == 1.0
        assert jl.jl_bound is not None and jl.jl_bound > 0.0
        identity = fit_projection(vectors, 6, method="identity")
        assert identity.matrix.shape == (6, 16)
        assert_allclose(identity.matrix, np.eye(16)[:6], atol=1e-15)
        assert identity.method == "identity"

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            fit_projection(np.zeros((3, 4)), 2, method="bogus")


class TestProjectionApply:
    def test_1d_and_2d_input(self):
        rng = np.random.default_rng(2)
        proj = fit_projection(rng.standard_normal((10, 12)), 3, method="pca")
        x = rng.standard_normal(12)
        single = proj.apply(x)
        assert single.shape == (3,)
        batch = proj.apply(np.stack([x, 2.0 * x]))
        assert batch.shape == (2, 3)
        assert_allclose(batch[0], single, atol=1e-14)
        # Projection is linear (means are zero for the linear PCA variant used
        # to keep global sections global): scaling the input scales the output.
        assert_allclose(batch[1], 2.0 * single, atol=1e-12)

    def test_wrong_input_dimension_raises(self):
        proj = fit_projection(np.zeros((4, 7)), 2, method="identity")
        with pytest.raises(ValueError):
            proj.apply(np.zeros(6))


class TestStackLayerVectors:
    def test_stalk_is_unit_norm_single_and_multi_layer(self):
        rng = np.random.default_rng(3)
        pooled = {1: rng.standard_normal(6) * 5.0, 2: rng.standard_normal(6) * 0.1}
        single = stack_layer_vectors(pooled, [1])
        assert_allclose(np.linalg.norm(single), 1.0, atol=1e-12)
        multi = stack_layer_vectors(pooled, [1, 2])
        assert multi.size == 12
        # Per-layer normalisation keeps a large-activation layer from dominating
        # the concatenated stalk.
        assert_allclose(np.linalg.norm(multi), 1.0, atol=1e-12)
        expected = np.concatenate(
            [pooled[1] / np.linalg.norm(pooled[1]), pooled[2] / np.linalg.norm(pooled[2])]
        ) / np.sqrt(2.0)
        assert_allclose(multi, expected, atol=1e-12)


class TestSpans:
    def test_tail_span_is_valid_and_non_empty(self):
        batch = _batch()
        span = tail_span(batch, 2)
        assert 0 <= span.start < span.end <= len(TEXT)
        assert span.text == TEXT[span.start : span.end] == "foo bar"
        indices = batch.index_span(span)
        assert indices.size >= 2
        assert indices.tolist() == [3, 4]

    def test_tail_span_skips_zero_width_special_tokens(self):
        batch = _batch()
        span = tail_span(batch, 5)  # more tokens than content tokens
        assert span.start == 0
        assert span.end == len(TEXT)

    def test_answer_span_is_valid_and_non_empty(self):
        batch = _batch()
        span = answer_span(batch, 6)
        assert (span.start, span.end) == (6, len(TEXT))
        assert span.text == "world foo bar"
        assert batch.index_span(span).size > 0
        # Clamped negative starts and rejected out-of-range starts.
        assert answer_span(batch, -5).start == 0
        with pytest.raises(ValueError):
            answer_span(batch, len(TEXT))


class TestBuildStalks:
    def test_unit_norm_rows_from_one_shared_projection(self):
        rng = np.random.default_rng(4)
        raw = rng.standard_normal((8, 32))
        labels = [f"node-{i}" for i in range(8)]
        stalk = build_stalks(raw, dim=6, method="pca", seed=0, labels=labels)
        assert stalk.vectors.shape == (8, 6)
        assert stalk.n_nodes == 8
        assert stalk.dim == 6
        assert stalk.raw.shape == (8, 32)
        assert stalk.labels == labels
        assert stalk.projection.output_dim == 6
        assert_allclose(np.linalg.norm(stalk.vectors, axis=1), 1.0, atol=1e-12)
        # A single projection was fitted for the whole family: re-applying it
        # to the raw vectors reproduces every stored stalk row exactly.
        recomputed = normalize_rows(stalk.projection.apply(raw))
        assert_allclose(stalk.vectors, recomputed, atol=1e-12)

    def test_non_finite_input_raises_numerical_error(self):
        raw = np.zeros((4, 6))
        raw[1, 2] = np.nan
        with pytest.raises(NumericalError):
            build_stalks(raw, dim=3)
        raw[1, 2] = np.inf
        with pytest.raises(NumericalError):
            build_stalks(raw, dim=3)
