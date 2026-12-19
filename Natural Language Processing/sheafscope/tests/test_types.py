"""Unit tests for :mod:`sheafscope.core.types` -- the shared value types.

These are small and dependency-free, but everything downstream (spans, graph
validation, token offsets) relies on their invariants.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sheafscope.core.types import Edge, HiddenStateBatch, Section, SheafGraph, Span, Trace


class TestSpan:
    def test_length_overlap_intersection(self):
        a = Span(2, 8, "abcdef")
        b = Span(5, 12, "fghij")
        assert a.length == 6
        assert b.length == 7
        assert a.overlaps(b) and b.overlaps(a)
        assert a.intersection(b) == Span(5, 8)
        assert Span(0, 2).overlaps(Span(2, 4)) is False  # half-open spans
        assert a.intersection(Span(8, 10)) is None
        # A degenerate span has length 0 and empty intersection.
        empty = Span(3, 3)
        assert empty.length == 0
        assert empty.intersection(Span(0, 10)) is None

    def test_to_dict(self):
        assert Span(1, 4, "abc", unit="token").to_dict() == {
            "start": 1,
            "end": 4,
            "text": "abc",
            "unit": "token",
        }


class TestEdgeAndSection:
    def test_edge_key_is_order_independent(self):
        assert Edge(3, 1).key == (1, 3) == Edge(1, 3).key

    def test_edge_validation(self):
        with pytest.raises(ValueError):
            Edge(2, 2)  # self-loops are rejected
        with pytest.raises(ValueError):
            Edge(0, 1, weight=-0.5)

    def test_section_requires_a_one_dimensional_value(self):
        assert Section(node=0, value=np.zeros(3)).node == 0
        with pytest.raises(ValueError):
            Section(node=0, value=np.zeros((2, 3)))


class TestSheafGraph:
    def test_basic_properties_and_neighbours(self):
        graph = SheafGraph(n_nodes=4, edges=[Edge(0, 1), Edge(1, 2), Edge(3, 0)], name="g")
        assert len(graph) == 4
        assert graph.n_edges == 3
        assert graph.neighbours()[1] == {0, 2}
        assert graph.neighbours()[2] == {1}
        payload = graph.to_dict()
        assert payload["n_nodes"] == 4
        assert payload["n_edges"] == 3
        assert [row["u"] for row in payload["edges"]] == [0, 1, 3]

    def test_validation(self):
        with pytest.raises(ValueError):
            SheafGraph(n_nodes=-1, edges=[])
        with pytest.raises(ValueError):
            SheafGraph(n_nodes=2, edges=[Edge(0, 2)])  # out of range
        with pytest.raises(ValueError):
            SheafGraph(n_nodes=2, edges=[], node_labels=["only-one"])


class TestHiddenStateBatch:
    @staticmethod
    def _batch() -> HiddenStateBatch:
        text = "ab cde"
        tokens = ["a", "b", "cde"]
        offsets = np.array([[0, 1], [1, 2], [3, 6]])
        rng = np.random.default_rng(0)
        return HiddenStateBatch(
            text=text,
            tokens=tokens,
            offsets=offsets,
            layers={0: rng.standard_normal((3, 4)), 1: rng.standard_normal((3, 4))},
            model="synthetic",
        )

    def test_properties(self):
        batch = self._batch()
        assert batch.n_tokens == 3
        assert batch.hidden_dim == 4
        assert batch.layer_ids() == [0, 1]

    def test_index_span(self):
        batch = self._batch()
        assert batch.index_span(Span(0, 2)).tolist() == [0, 1]
        assert batch.index_span(Span(4, 6)).tolist() == [2]
        assert batch.index_span(Span(2, 3)).size == 0
        with pytest.raises(ValueError):
            batch.index_span(Span(0, 1, unit="token"))

    def test_pool_modes(self):
        batch = self._batch()
        states = batch.layers[1]
        assert_allclose(batch.pool(1), states.mean(axis=0), atol=1e-14)
        assert_allclose(batch.pool(1, mode="last"), states[-1], atol=1e-14)
        assert_allclose(batch.pool(1, mode="max"), states.max(axis=0), atol=1e-14)
        sub = batch.pool(1, Span(3, 6))
        assert_allclose(sub, states[2], atol=1e-14)
        with pytest.raises(ValueError):
            batch.pool(1, Span(6, 7))  # no tokens inside the span
        with pytest.raises(ValueError):
            batch.pool(1, mode="median")


class TestTrace:
    def test_response_span_and_validation(self):
        trace = Trace(prompt="Q: ?", response="A!")
        span = trace.response_span
        assert (span.start, span.end) == (len("Q: ?"), len("Q: ?") + len("A!"))
        assert span.text == "A!"
        with pytest.raises(TypeError):
            Trace(prompt=b"bytes", response="ok")
        with pytest.raises(TypeError):
            Trace(prompt="ok", response=123)
