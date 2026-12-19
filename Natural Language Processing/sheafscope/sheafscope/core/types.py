"""Core value types shared across SheafScope.

These are deliberately plain dataclasses / numpy arrays: they serialise to JSON
without a schema layer, they are cheap to copy, and they impose no framework
dependency on embedders.

Terminology
-----------
Cellular sheaf
    A presheaf over a graph.  Every node ``v`` carries a vector space (its
    *stalk*) ``F(v) ~= R^{d_v}``.  Every edge ``e: u -- v`` carries two linear
    *restriction maps* ``rho_{e,u}: F(u) -> F(e)`` and ``rho_{e,v}: F(v) -> F(e)``
    into a common *edge stalk* ``F(e) ~= R^{d_e}``.

Section
    A choice of one vector per node.  A *global section* is a section that is
    compatible on every edge: ``rho_{e,u} s_u == rho_{e,v} s_v`` for all ``e``.

Gluing obstruction
    The failure of a family of local sections to assemble into a global one.
    It is measured by the sheaf Laplacian ``L = delta^T W delta`` and lives in
    the cohomology group ``H^1`` of the sheaf.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class Span:
    """A character span in a source text.

    Attributes
    ----------
    start, end:
        Half-open character offsets into the text the span was extracted from.
    text:
        The span's text, cached for rendering/reporting.
    unit:
        ``"char"`` (default) or ``"token"`` -- how offsets should be read.
    """

    start: int
    end: int
    text: str = ""
    unit: str = "char"

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end

    def intersection(self, other: "Span") -> "Span | None":
        start, end = max(self.start, other.start), min(self.end, other.end)
        if start >= end:
            return None
        return Span(start, end, self.text if self.text == other.text else "")

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "text": self.text, "unit": self.unit}


@dataclass(frozen=True, slots=True)
class Edge:
    """An edge of the base graph.

    ``kind`` records *why* two contexts are related; it is used by the repair
    stage and by the axiom-conformance report (edges with different provenance
    may carry different restriction-map families).
    """

    u: int
    v: int
    kind: str = "generic"
    weight: float = 1.0
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.u == self.v:
            raise ValueError("self-loops are not supported by the cellular sheaf layer")
        if self.weight < 0:
            raise ValueError("edge weights must be non-negative")

    @property
    def key(self) -> tuple[int, int]:
        return (self.u, self.v) if self.u <= self.v else (self.v, self.u)


@dataclass(frozen=True, slots=True)
class Section:
    """One local section: the stalk value attached to a single node."""

    node: int
    value: np.ndarray

    def __post_init__(self) -> None:
        if self.value.ndim != 1:
            raise ValueError(f"section value must be 1-D, got shape {self.value.shape}")


@dataclass
class SheafGraph:
    """The combinatorial base space of a sheaf, plus per-node provenance.

    A ``SheafGraph`` carries no linear algebra: it is the *site* over which the
    sheaf is built.  Keeping it separate means graphs can be inspected, logged,
    diffed and unit-tested without a model or a metric.
    """

    n_nodes: int
    edges: Sequence[Edge]
    node_spans: Sequence[Span | None] = ()
    node_labels: Sequence[str] = ()
    node_kinds: Sequence[str] = ()
    name: str = "graph"
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_nodes < 0:
            raise ValueError("n_nodes must be non-negative")
        if self.node_spans and len(self.node_spans) != self.n_nodes:
            raise ValueError("node_spans must be empty or have length n_nodes")
        if self.node_labels and len(self.node_labels) != self.n_nodes:
            raise ValueError("node_labels must be empty or have length n_nodes")
        if self.node_kinds and len(self.node_kinds) != self.n_nodes:
            raise ValueError("node_kinds must be empty or have length n_nodes")
        for e in self.edges:
            if not (0 <= e.u < self.n_nodes and 0 <= e.v < self.n_nodes):
                raise ValueError(f"edge ({e.u}, {e.v}) out of range for {self.n_nodes} nodes")

    def __len__(self) -> int:
        return self.n_nodes

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def neighbours(self) -> list[set[int]]:
        adj: list[set[int]] = [set() for _ in range(self.n_nodes)]
        for e in self.edges:
            adj[e.u].add(e.v)
            adj[e.v].add(e.u)
        return adj

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "edges": [
                {"u": e.u, "v": e.v, "kind": e.kind, "weight": e.weight} for e in self.edges
            ],
            "node_labels": list(self.node_labels),
            "node_kinds": list(self.node_kinds),
            "meta": dict(self.meta),
        }


@dataclass
class Generation:
    """One sampled completion."""

    text: str
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class HiddenStateBatch:
    """Hidden states for one text, with token/character alignments.

    ``layers`` maps a layer index (0 = embeddings, 1..N = transformer blocks) to
    an array of shape ``(n_tokens, hidden_dim)``.  ``offsets`` has shape
    ``(n_tokens, 2)`` and holds half-open character offsets so callers can pool
    states over arbitrary text spans without re-tokenising.
    """

    text: str
    tokens: list[str]
    offsets: np.ndarray
    layers: dict[int, np.ndarray]
    model: str = ""

    def __post_init__(self) -> None:
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        if self.offsets.ndim != 2 or self.offsets.shape[1] != 2:
            raise ValueError("offsets must have shape (n_tokens, 2)")
        n = self.offsets.shape[0]
        if len(self.tokens) != n:
            raise ValueError("tokens and offsets disagree on length")
        for layer, states in self.layers.items():
            if states.ndim != 2 or states.shape[0] != n:
                raise ValueError(f"layer {layer} has shape {states.shape}, expected ({n}, hidden)")

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def hidden_dim(self) -> int:
        return next(iter(self.layers.values())).shape[1]

    def layer_ids(self) -> list[int]:
        return sorted(self.layers)

    def index_span(self, span: Span) -> np.ndarray:
        """Token indices whose character offsets intersect ``span``."""
        if span.unit != "char":
            raise ValueError("Span.index requires char offsets")
        mask = (self.offsets[:, 0] < span.end) & (self.offsets[:, 1] > span.start)
        return np.flatnonzero(mask)

    def pool(self, layer: int, span: Span | None = None, *, mode: str = "mean") -> np.ndarray:
        """Pool hidden states over a span (or the whole text) into one vector."""
        states = self.layers[layer]
        if span is None:
            idx = np.arange(states.shape[0])
        else:
            idx = self.index_span(span)
        if idx.size == 0:
            raise ValueError(f"span {span} contains no tokens")
        sub = states[idx]
        if mode == "mean":
            return sub.mean(axis=0)
        if mode == "last":
            return sub[-1]
        if mode == "max":
            return sub.max(axis=0)
        raise ValueError(f"unknown pooling mode {mode!r}")


@dataclass
class Trace:
    """A single analysis artefact: prompt, optional context, and response."""

    prompt: str
    response: str
    context: str | None = None
    system: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(self.response, str):
            raise TypeError("response must be a string")

    @property
    def response_span(self) -> Span:
        """Character span of the response inside ``prompt + response``."""
        return Span(len(self.prompt), len(self.prompt) + len(self.response), self.response)
