"""Cellular sheaves, the coboundary operator and the sheaf Laplacian.

This module is the algebraic heart of SheafScope.  It is model-agnostic: it
takes a base graph and a family of restriction maps and exposes the cochain
complex

    C^0 --delta^0--> C^1 --delta^1--> 0

together with the (weighted) sheaf Laplacian

    L = (delta^0)^T W (delta^0)   :  C^0 -> C^0 .

Nothing here knows about language models; that coupling lives in
``sheafscope.analysis``.  The separation is what makes the mathematics testable
against known examples (see ``tests/test_sheaf_algebra.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from sheafscope.core.errors import SheafConstructionError
from sheafscope.core.types import Edge, Section, SheafGraph

_SECTION_TOL = 1e-9


@dataclass
class BlockSparse:
    """A block-sparse matrix with fixed block row/column partitions.

    Blocks are stored as ``{(i, j): matrix}`` where ``matrix`` has shape
    ``(row_dims[i], col_dims[j])``.  This is exactly the structure of the
    coboundary operator of a cellular sheaf: it is block-diagonal by edge on the
    row side and block-diagonal by node on the column side.
    """

    row_dims: np.ndarray
    col_dims: np.ndarray
    blocks: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.row_dims = np.asarray(self.row_dims, dtype=np.int64)
        self.col_dims = np.asarray(self.col_dims, dtype=np.int64)
        if np.any(self.row_dims < 0) or np.any(self.col_dims < 0):
            raise SheafConstructionError("block dimensions must be non-negative")
        for (i, j), m in self.blocks.items():
            if not (0 <= i < self.row_dims.size and 0 <= j < self.col_dims.size):
                raise SheafConstructionError(f"block index {(i, j)} out of range")
            want = (int(self.row_dims[i]), int(self.col_dims[j]))
            if m.shape != want:
                raise SheafConstructionError(f"block {(i, j)} has shape {m.shape}, expected {want}")

    @property
    def rows(self) -> int:
        return int(self.row_dims.sum())

    @property
    def cols(self) -> int:
        return int(self.col_dims.sum())

    def _offsets(self) -> tuple[np.ndarray, np.ndarray]:
        ro = np.zeros(self.row_dims.size + 1, dtype=np.int64)
        np.cumsum(self.row_dims, out=ro[1:])
        co = np.zeros(self.col_dims.size + 1, dtype=np.int64)
        np.cumsum(self.col_dims, out=co[1:])
        return ro, co

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """``y = A x``."""
        x = np.asarray(x, dtype=np.float64)
        if x.size != self.cols:
            raise ValueError(f"expected vector of length {self.cols}, got {x.size}")
        ro, co = self._offsets()
        y = np.zeros(self.rows)
        for (i, j), m in self.blocks.items():
            y[ro[i] : ro[i + 1]] += m @ x[co[j] : co[j + 1]]
        return y

    def rmatvec(self, y: np.ndarray) -> np.ndarray:
        """``x = A^T y``."""
        y = np.asarray(y, dtype=np.float64)
        if y.size != self.rows:
            raise ValueError(f"expected vector of length {self.rows}, got {y.size}")
        ro, co = self._offsets()
        x = np.zeros(self.cols)
        for (i, j), m in self.blocks.items():
            x[co[j] : co[j + 1]] += m.T @ y[ro[i] : ro[i + 1]]
        return x

    def to_dense(self) -> np.ndarray:
        dense = np.zeros((self.rows, self.cols))
        ro, co = self._offsets()
        for (i, j), m in self.blocks.items():
            dense[ro[i] : ro[i + 1], co[j] : co[j + 1]] += m
        return dense

    def scaled(self, weights: np.ndarray) -> "BlockSparse":
        """Row-block scaling: ``diag(sqrt(w)) A`` (edges weighted by ``w``)."""
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.size != self.row_dims.size:
            raise ValueError("one weight per edge block is required")
        if np.any(w < 0):
            raise ValueError("edge weights must be non-negative")
        sqrt_w = np.sqrt(w)
        blocks = {
            (i, j): m * sqrt_w[i] for (i, j), m in self.blocks.items()
        }
        return BlockSparse(self.row_dims, self.col_dims, blocks)


@dataclass
class EnergyBreakdown:
    """Decomposition of the gluing energy of a section family."""

    total: float
    per_edge: np.ndarray
    per_edge_normalized: np.ndarray
    per_node: np.ndarray
    n_nodes: int
    n_edges: int

    @property
    def edge_share(self) -> np.ndarray:
        total = float(self.per_edge.sum())
        if total <= 1e-15:
            return np.zeros_like(self.per_edge)
        return self.per_edge / total

    def top_edges(self, k: int = 5) -> list[tuple[int, float]]:
        if self.per_edge.size == 0:
            return []
        order = np.argsort(self.per_edge)[::-1][:k]
        return [(int(i), float(self.per_edge[i])) for i in order]

    def to_dict(self) -> dict[str, float | list[float] | int]:
        return {
            "total": self.total,
            "per_edge": self.per_edge.tolist(),
            "per_node": self.per_node.tolist(),
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "edge_share": self.edge_share.tolist(),
        }


class CellularSheaf:
    """A cellular sheaf over a graph, stored as its restriction maps.

    Parameters
    ----------
    graph:
        The combinatorial base space.
    node_dims:
        Stalk dimension per node.
    restrictions:
        One ``(A_u, A_v)`` pair per edge, or a single callable
        ``f(edge_index) -> (A_u, A_v)``.  ``A_u`` has shape
        ``(edge_dim(e), node_dim(u))``.
    edge_dims:
        Edge-stalk dimensions; inferred from the maps when omitted.
    weights:
        Optional non-negative per-edge weights (the ``W`` of ``delta^T W delta``).
    name:
        Human readable identifier used in reports.
    """

    def __init__(
        self,
        graph: SheafGraph,
        node_dims: Sequence[int],
        restrictions: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        edge_dims: Sequence[int] | None = None,
        weights: Sequence[float] | None = None,
        name: str = "sheaf",
        restriction_fn=None,
    ) -> None:
        self.graph = graph
        self.name = name
        self.node_dims = np.asarray(list(node_dims), dtype=np.int64)
        if self.node_dims.size != graph.n_nodes:
            raise SheafConstructionError(
                f"node_dims has {self.node_dims.size} entries for {graph.n_nodes} nodes"
            )
        if np.any(self.node_dims <= 0):
            raise SheafConstructionError("every node needs a positive stalk dimension")

        n_edges = graph.n_edges
        if restrictions is None and restriction_fn is None:
            raise SheafConstructionError("either restrictions or restriction_fn is required")

        if restriction_fn is not None:
            self._maps: list[tuple[np.ndarray, np.ndarray]] = [
                self._validated_map(i, restriction_fn(i), graph.edges[i]) for i in range(n_edges)
            ]
        else:
            assert restrictions is not None
            if len(restrictions) != n_edges:
                raise SheafConstructionError(
                    f"expected {n_edges} restriction-map pairs, got {len(restrictions)}"
                )
            self._maps = [
                self._validated_map(i, pair, graph.edges[i]) for i, pair in enumerate(restrictions)
            ]

        dims = np.array([m[0].shape[0] for m in self._maps], dtype=np.int64)
        if edge_dims is not None:
            declared = np.asarray(list(edge_dims), dtype=np.int64)
            if declared.shape != dims.shape or not np.array_equal(declared, dims):
                raise SheafConstructionError(
                    f"declared edge dims {declared.tolist()} disagree with maps {dims.tolist()}"
                )
        self.edge_dims = dims
        if weights is None:
            self.weights = np.ones(n_edges)
        else:
            self.weights = np.asarray(list(weights), dtype=np.float64)
            if self.weights.size != n_edges:
                raise SheafConstructionError("one weight per edge is required")
        self._coboundary: BlockSparse | None = None
        self._uniform_identity = self._detect_uniform_identity()

    @staticmethod
    def _validated_map(
        i: int, pair: tuple[np.ndarray, np.ndarray], edge: Edge
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            a_u, a_v = pair
        except Exception as exc:  # pragma: no cover - defensive
            raise SheafConstructionError(f"edge {i} map pair is malformed: {exc}") from exc
        a_u = np.asarray(a_u, dtype=np.float64)
        a_v = np.asarray(a_v, dtype=np.float64)
        if a_u.ndim != 2 or a_v.ndim != 2:
            raise SheafConstructionError(f"edge {i} maps must be 2-D")
        if a_u.shape[0] != a_v.shape[0]:
            raise SheafConstructionError(
                f"edge {i} maps disagree on edge-stalk dimension "
                f"({a_u.shape[0]} vs {a_v.shape[0]})"
            )
        if not (np.all(np.isfinite(a_u)) and np.all(np.isfinite(a_v))):
            raise SheafConstructionError(f"edge {i} maps contain non-finite entries")
        del edge
        return a_u, a_v

    # ------------------------------------------------------------------ builders
    @classmethod
    def identity(
        cls,
        graph: SheafGraph,
        dims: int | Sequence[int],
        *,
        weights: Sequence[float] | None = None,
        names: Sequence[str] | None = None,
        name: str = "identity",
    ) -> "CellularSheaf":
        """The constant sheaf: identity restriction maps on every edge.

        For this sheaf ``H^0`` is the space of locally constant sections and
        ``H^1 ~= R^{d * b_1(G)}``, where ``b_1`` is the first Betti number of
        the base graph.  It is the canonical choice for comparing
        representations expressed in a *shared basis* (all contexts encoded by
        the same model at the same layer).
        """
        if isinstance(dims, (int, np.integer)):
            node_dims = [int(dims)] * graph.n_nodes
        else:
            node_dims = [int(d) for d in dims]
        if len(node_dims) != graph.n_nodes:
            raise SheafConstructionError("dims must be an int or one value per node")

        def _restriction(i: int) -> tuple[np.ndarray, np.ndarray]:
            e = graph.edges[i]
            d_u, d_v = node_dims[e.u], node_dims[e.v]
            d_e = min(d_u, d_v)
            a_u = np.eye(d_u)[:d_e]
            a_v = np.eye(d_v)[:d_e]
            return a_u, a_v

        return cls(
            graph,
            node_dims,
            restriction_fn=_restriction,
            weights=weights,
            name=name,
        )

    @classmethod
    def from_sections_alignment(
        cls,
        graph: SheafGraph,
        anchor_u: Mapping[int, np.ndarray],
        anchor_v: Mapping[int, np.ndarray],
        dims: int,
        *,
        labels: Sequence[str] | None = None,
        name: str = "alignment",
        **kwargs,
    ) -> "CellularSheaf":
        """Orthogonal (Procrustes) transport maps estimated from anchor vectors.

        ``anchor_u[i]`` are vectors in node ``i``'s frame that correspond to the
        same underlying meaning as ``anchor_v[i]`` in the other endpoint's
        frame (e.g. representations of the overlapping text in two windows).
        The fitted map is orthogonal, hence a metric isometry (axiom A4) and a
        gauge-covariant transport (axiom A5).
        """
        from sheafscope.core.linalg import orthogonal_procrustes

        def _restriction(i: int) -> tuple[np.ndarray, np.ndarray]:
            e = graph.edges[i]
            if e.u not in anchor_u or e.v not in anchor_v:
                eye = np.eye(dims)
                return eye, eye
            a = np.atleast_2d(np.asarray(anchor_u[e.u], dtype=np.float64))
            b = np.atleast_2d(np.asarray(anchor_v[e.v], dtype=np.float64))
            if a.shape[0] != b.shape[0]:
                raise SheafConstructionError(
                    f"edge {i} has {a.shape[0]} and {b.shape[0]} anchors"
                )
            r = orthogonal_procrustes(a, b)
            return r, np.eye(dims)

        return cls(graph, [dims] * graph.n_nodes, restriction_fn=_restriction, name=name, **kwargs)

    def _detect_uniform_identity(self) -> bool:
        """True when every stalk has the same dimension and every map is I.

        In that case ``L = L_G (x) I_d``: the spectrum is the graph Laplacian's
        spectrum tiled ``d`` times, and the harmonic projection is the
        per-component mean.  The analysis layer uses this to compute the exact
        spectrum in ``O(n^3)`` instead of ``O((n d)^3)``.
        """
        dims = self.node_dims.tolist()
        if not dims or len(set(dims)) != 1:
            return False
        d = int(dims[0])
        eye = np.eye(d)
        for a_u, a_v in self._maps:
            if a_u.shape != (d, d) or a_v.shape != (d, d):
                return False
            if not (np.array_equal(a_u, eye) and np.array_equal(a_v, eye)):
                return False
        return True

    @property
    def is_uniform_identity(self) -> bool:
        """Whether the closed-form spectrum applies to this sheaf."""
        return self._uniform_identity

    # ------------------------------------------------------------------ algebra
    def coboundary(self) -> BlockSparse:
        """``delta^0: C^0 -> C^1`` as a block-sparse matrix.

        Row block ``e`` holds ``[rho_{e,u}  -rho_{e,v}]`` in the column blocks
        of ``u`` and ``v``.  With edge weights ``W`` the weighted coboundary is
        ``diag(sqrt(W)) delta``.
        """
        if self._coboundary is None:
            blocks: dict[tuple[int, int], np.ndarray] = {}
            for i, edge in enumerate(self.graph.edges):
                a_u, a_v = self._maps[i]
                blocks[(i, edge.u)] = blocks.get((i, edge.u), 0) + a_u
                blocks[(i, edge.v)] = blocks.get((i, edge.v), 0) - a_v
            self._coboundary = BlockSparse(self.edge_dims, self.node_dims, blocks)
        return self._coboundary

    @property
    def c0_dim(self) -> int:
        return int(self.node_dims.sum())

    @property
    def c1_dim(self) -> int:
        return int(self.edge_dims.sum())

    def laplacian_matvec(self, x: np.ndarray, *, weighted: bool = True) -> np.ndarray:
        """``L x`` without materialising ``L``."""
        delta = self.coboundary()
        dx = delta.matvec(x)
        if weighted:
            # L = delta^T W delta: scale the edge residuals by w, not sqrt(w).
            dx = dx * np.repeat(self.weights, self.edge_dims)
        return delta.rmatvec(dx)

    def laplacian_dense(self, *, weighted: bool = True) -> np.ndarray:
        """Dense ``L``; intended for small graphs and exact spectra."""
        delta = self.coboundary().to_dense()
        if weighted:
            w = np.repeat(self.weights, self.edge_dims)
            return delta.T @ (delta * w[:, None])
        return delta.T @ delta

    def pack(self, sections: Sequence[Section | np.ndarray]) -> np.ndarray:
        """Stack per-node stalk values into a single ``C^0`` vector."""
        if len(sections) != self.graph.n_nodes:
            raise ValueError(f"expected {self.graph.n_nodes} sections, got {len(sections)}")
        out = np.zeros(self.c0_dim)
        offset = 0
        for i, s in enumerate(sections):
            vec = s.value if isinstance(s, Section) else np.asarray(s, dtype=np.float64)
            d = int(self.node_dims[i])
            if vec.size != d:
                raise ValueError(f"section {i} has dim {vec.size}, stalk dim is {d}")
            out[offset : offset + d] = vec
            offset += d
        return out

    def unpack(self, x: np.ndarray) -> list[np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        if x.size != self.c0_dim:
            raise ValueError(f"expected vector of length {self.c0_dim}, got {x.size}")
        out, offset = [], 0
        for d in self.node_dims:
            out.append(x[offset : offset + int(d)])
            offset += int(d)
        return out

    def residues(self, x: np.ndarray) -> np.ndarray:
        """Stacked edge residuals ``delta^0 x`` (shape ``(c1_dim,)``)."""
        return self.coboundary().matvec(np.asarray(x, dtype=np.float64))

    def energy(self, x: np.ndarray, *, normalize: bool = True) -> EnergyBreakdown:
        """Gluing energy ``||delta x||_W^2`` with per-edge and per-node attribution.

        Per-node attribution uses the edge incidence: a node's share is half the
        weighted energy of its incident edges (each edge is shared by two
        nodes), which is the natural decomposition for the quadratic form
        ``x^T L x``.
        """
        x = np.asarray(x, dtype=np.float64)
        r = self.residues(x)
        offsets = np.zeros(self.edge_dims.size + 1, dtype=np.int64)
        np.cumsum(self.edge_dims, out=offsets[1:])
        per_edge = np.array(
            [float(np.sum(r[offsets[i] : offsets[i + 1]] ** 2)) for i in range(self.edge_dims.size)]
        )
        weighted = per_edge * self.weights
        per_node = np.zeros(self.graph.n_nodes)
        for i, e in enumerate(self.graph.edges):
            per_node[e.u] += 0.5 * weighted[i]
            per_node[e.v] += 0.5 * weighted[i]
        if normalize:
            norm_sq = float(x @ x)
            denom = norm_sq if norm_sq > _SECTION_TOL else 1.0
            per_edge_norm = per_edge / denom
        else:
            per_edge_norm = per_edge.copy()
        return EnergyBreakdown(
            total=float(weighted.sum()),
            per_edge=weighted,
            per_edge_normalized=per_edge_norm,
            per_node=per_node,
            n_nodes=self.graph.n_nodes,
            n_edges=self.edge_dims.size,
        )

    def restriction(self, edge_index: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``(A_u, A_v)`` pair of edge ``edge_index``."""
        return self._maps[edge_index]

    def transport(self, src: int, dst: int, value: np.ndarray) -> np.ndarray:
        """Transport a stalk value along the unique path (BFS) to another node.

        Used by the diagnosis layer to express every local section in a common
        frame before comparing them, and by the axiom checks to test the
        composition law.  Raises ``KeyError`` when the nodes are disconnected.
        """
        from collections import deque

        adj: list[list[tuple[int, int]]] = [[] for _ in range(self.graph.n_nodes)]
        for i, e in enumerate(self.graph.edges):
            adj[e.u].append((e.v, i))
            adj[e.v].append((e.u, i))
        prev: dict[int, tuple[int, int] | None] = {src: None}
        queue = deque([src])
        while queue:
            node = queue.popleft()
            if node == dst:
                break
            for nxt, i in adj[node]:
                if nxt not in prev:
                    prev[nxt] = (node, i)
                    queue.append(nxt)
        if dst not in prev:
            raise KeyError(f"nodes {src} and {dst} are not connected")
        path: list[tuple[int, int, int]] = []
        cur = dst
        while prev[cur] is not None:
            parent, i = prev[cur]  # type: ignore[misc]
            path.append((parent, cur, i))
            cur = parent
        vec = np.asarray(value, dtype=np.float64)
        for parent, child, i in reversed(path):
            e = self.graph.edges[i]
            a_u, a_v = self._maps[i]
            # Move from parent's frame into child's frame, then invert.
            if parent == e.u and child == e.v:
                # rho_u s_u = rho_v s_v  =>  s_v = pinv(rho_v) rho_u s_u
                vec = np.linalg.pinv(a_v) @ (a_u @ vec)
            else:
                vec = np.linalg.pinv(a_u) @ (a_v @ vec)
        return vec

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "n_nodes": self.graph.n_nodes,
            "n_edges": self.graph.n_edges,
            "c0_dim": self.c0_dim,
            "c1_dim": self.c1_dim,
            "graphs": self.graph.to_dict(),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CellularSheaf(name={self.name!r}, nodes={self.graph.n_nodes}, "
            f"edges={self.graph.n_edges}, c0={self.c0_dim}, c1={self.c1_dim})"
        )


def connected_components(graph: SheafGraph) -> list[list[int]]:
    """Node partition into connected components."""
    adj = graph.neighbours()
    seen = [False] * graph.n_nodes
    comps: list[list[int]] = []
    for start in range(graph.n_nodes):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for nxt in adj[node]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        comps.append(sorted(comp))
    return comps


def betti_1(graph: SheafGraph) -> int:
    """First Betti number: ``E - N + components``."""
    return graph.n_edges - graph.n_nodes + len(connected_components(graph))


def build_sheaf(
    graph: SheafGraph,
    node_vectors: Sequence[np.ndarray],
    *,
    restriction: str = "identity",
    weights: Sequence[float] | None = None,
    name: str = "sheaf",
) -> CellularSheaf:
    """Convenience constructor used by the analysis layer.

    ``restriction`` is one of:

    ``"identity"``
        Shared-basis comparison (default; exact metric isometry).
    ``"procrustes"``
        Per-edge orthogonal transport fitted on the two nodes' own vectors -- a
        fallback when frames are not guaranteed to agree (see
        :meth:`CellularSheaf.from_sections_alignment` for the anchored form).
    """
    graph_dim = int(np.asarray(node_vectors[0]).size)
    if any(int(np.asarray(v).size) != graph_dim for v in node_vectors):
        raise SheafConstructionError("all node vectors must share a dimension for this builder")
    if restriction == "identity":
        return CellularSheaf.identity(graph, graph_dim, weights=weights, name=name)
    if restriction == "procrustes":
        def _fn(i: int) -> tuple[np.ndarray, np.ndarray]:
            e = graph.edges[i]
            a = np.atleast_2d(np.asarray(node_vectors[e.u], dtype=np.float64))
            b = np.atleast_2d(np.asarray(node_vectors[e.v], dtype=np.float64))
            from sheafscope.core.linalg import orthogonal_procrustes

            r = orthogonal_procrustes(a, b)
            return r, np.eye(graph_dim)

        return CellularSheaf(graph, [graph_dim] * graph.n_nodes, restriction_fn=_fn, weights=weights, name=name)
    raise SheafConstructionError(f"unknown restriction family {restriction!r}")


def sections_from_vectors(vectors: Iterable[np.ndarray]) -> list[Section]:
    return [Section(node=i, value=np.asarray(v, dtype=np.float64)) for i, v in enumerate(vectors)]
