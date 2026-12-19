"""Failure localisation: where in a meaning space did gluing break?

Given a sheaf, a section family and its spectrum, this module answers three
operational questions:

1. **Which edges carry the obstruction?**  Per-edge energy, normalised and
   ranked.
2. **Which nodes are responsible?**  The Hodge residual ``s - P_harm s`` assigns
   to each node the part of its local meaning that no global section explains.
3. **What is the dominant partition?**  The Fiedler vector of the sheaf
   Laplacian splits the contexts into two groups whose mutual gluing is the
   primary failure mode.  For a claim graph this reads as "the response
   contradicts itself across these two groups of statements".

Localisation is what turns a scalar score into an actionable diagnosis: a user
(and the repair loop) gets character spans, not just a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from sheafscope.core.types import SheafGraph, Span
from sheafscope.sheaf.cellular import CellularSheaf, EnergyBreakdown, connected_components
from sheafscope.sheaf.spectrum import SheafSpectrum, spectral_bisection


@dataclass
class FailureCluster:
    """A connected group of high-energy edges (one local-to-global failure)."""

    nodes: list[int]
    edges: list[int]
    energy: float
    share: float
    spans: list[Span] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    severity: str = "medium"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": list(self.edges),
            "energy": self.energy,
            "share": self.share,
            "spans": [s.to_dict() for s in self.spans],
            "labels": list(self.labels),
            "severity": self.severity,
            "detail": dict(self.detail),
        }


@dataclass
class LocalizationResult:
    edge_energy: np.ndarray
    edge_share: np.ndarray
    edge_rank: np.ndarray
    node_obstruction: np.ndarray
    node_share: np.ndarray
    clusters: list[FailureCluster]
    partition: np.ndarray
    cut_ratio: float
    support_size: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_energy": self.edge_energy.tolist(),
            "edge_share": self.edge_share.tolist(),
            "edge_rank": self.edge_rank.tolist(),
            "node_obstruction": self.node_obstruction.tolist(),
            "node_share": self.node_share.tolist(),
            "clusters": [c.to_dict() for c in self.clusters],
            "partition": self.partition.tolist(),
            "cut_ratio": self.cut_ratio,
            "support_size": self.support_size,
        }


def _severity(share: float) -> str:
    if share >= 0.5:
        return "critical"
    if share >= 0.25:
        return "high"
    if share >= 0.1:
        return "medium"
    return "low"


def localize(
    sheaf: CellularSheaf,
    sections: np.ndarray,
    spectrum: SheafSpectrum,
    *,
    spans: Sequence[Span | None] | None = None,
    labels: Sequence[str] | None = None,
    quantile: float = 0.75,
    max_clusters: int = 4,
    compute_partition: bool = True,
) -> LocalizationResult:
    """Attribute the gluing obstruction to edges, nodes and a bipartition."""
    x = np.asarray(sections, dtype=np.float64)
    energy: EnergyBreakdown = sheaf.energy(x, normalize=False)
    total = float(energy.per_edge.sum())
    share = energy.per_edge / total if total > 1e-15 else np.zeros_like(energy.per_edge)
    rank = np.argsort(share)[::-1]

    node_obstruction = np.asarray(spectrum.node_obstruction, dtype=np.float64)
    node_total = float(node_obstruction.sum())
    node_share = node_obstruction / node_total if node_total > 1e-15 else np.zeros_like(node_obstruction)

    graph: SheafGraph = sheaf.graph
    # Connected components of the high-energy edge subgraph.
    if energy.per_edge.size > 0:
        threshold = float(np.quantile(energy.per_edge, quantile))
        hot = np.flatnonzero(energy.per_edge >= threshold)
    else:
        hot = np.array([], dtype=int)

    parent = list(range(graph.n_nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in hot:
        e = graph.edges[int(i)]
        union(e.u, e.v)

    groups: dict[int, list[int]] = {}
    for i in hot:
        e = graph.edges[int(i)]
        groups.setdefault(find(e.u), []).append(int(i))

    clusters: list[FailureCluster] = []
    for root, edge_ids in groups.items():
        nodes = sorted({graph.edges[i].u for i in edge_ids} | {graph.edges[i].v for i in edge_ids})
        e = float(energy.per_edge[edge_ids].sum())
        node_spans = [spans[n] for n in nodes if spans and spans[n] is not None] if spans else []
        node_labels = [labels[n] for n in nodes if labels and n < len(labels)]
        clusters.append(
            FailureCluster(
                nodes=nodes,
                edges=sorted(edge_ids),
                energy=e,
                share=float(e / total) if total > 1e-15 else 0.0,
                spans=list(node_spans),
                labels=node_labels,
                severity=_severity(float(e / total) if total > 1e-15 else 0.0),
            )
        )
    clusters.sort(key=lambda c: c.energy, reverse=True)
    clusters = clusters[:max_clusters]

    if compute_partition and graph.n_edges > 0:
        partition, cut_ratio = spectral_bisection(sheaf)
    else:
        partition = np.ones(graph.n_nodes, dtype=np.int64)
        cut_ratio = 0.0

    support = exponent = 0.0
    share_energy = float(np.sum(share**2)) if share.size else 0.0
    if share_energy > 1e-24:
        support = 1.0 / share_energy  # participation ratio
        exponent = float(support / share.size)
    elif share.size:
        # Zero total energy: every edge is exactly compatible.  Report the
        # smallest possible support rather than dividing by zero.
        support = 1.0
        exponent = float(1.0 / share.size)

    return LocalizationResult(
        edge_energy=energy.per_edge,
        edge_share=share,
        edge_rank=rank,
        node_obstruction=node_obstruction,
        node_share=node_share,
        clusters=clusters,
        partition=partition,
        cut_ratio=float(cut_ratio),
        support_size=float(support),
    )


def greedy_min_inconsistent_set(
    sheaf: CellularSheaf, sections: np.ndarray, *, target_fraction: float = 0.05, max_rounds: int = 64
) -> list[int]:
    """Greedily remove the highest-energy edges until residual energy is small.

    The result is a small set of edges whose deletion makes the remaining
    section family nearly gluable -- the *support* of the ``H^1`` obstruction in
    the sense of minimal repair.  This is a greedy approximation to an NP-hard
    problem; it is used for diagnosis only, never for scoring.
    """
    x = np.asarray(sections, dtype=np.float64)
    edges = list(range(sheaf.graph.n_edges))
    if not edges:
        return []
    remaining = set(edges)
    base = float(np.sum(sheaf.energy(x).per_edge**2)) or 1.0
    removed: list[int] = []
    for _ in range(max_rounds):
        energy = sheaf.energy(x).per_edge
        if not remaining:
            break
        best, best_val = None, -1.0
        for i in remaining:
            if energy[i] > best_val:
                best, best_val = i, float(energy[i])
        if best is None or best_val <= 1e-12:
            break
        removed.append(best)
        remaining.discard(best)
        # Approximate residual after removal: subtract the edge contribution.
        residual = float(np.sum(energy**2) - best_val**2)
        if residual <= target_fraction * base:
            break
    return removed


def node_ranking(
    sheaf: CellularSheaf,
    sections: np.ndarray,
    spectrum: SheafSpectrum,
    *,
    spans: Sequence[Span | None] | None = None,
    labels: Sequence[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Rank nodes by Hodge obstruction, with optional span/label provenance."""
    node_obstruction = np.asarray(spectrum.node_obstruction, dtype=np.float64)
    order = np.argsort(node_obstruction)[::-1][:top_k]
    total = float(node_obstruction.sum()) or 1.0
    out: list[dict[str, Any]] = []
    for i in order:
        rec: dict[str, Any] = {
            "node": int(i),
            "obstruction": float(node_obstruction[i]),
            "share": float(node_obstruction[i] / total),
        }
        if spans and i < len(spans) and spans[i] is not None:
            rec["span"] = spans[i].to_dict()  # type: ignore[index]
        if labels and i < len(labels):
            rec["label"] = labels[i]
        out.append(rec)
    return out


def edge_table(
    sheaf: CellularSheaf,
    sections: np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Human-readable table of the highest-energy edges."""
    energy = sheaf.energy(sections, normalize=False)
    total = float(energy.per_edge.sum()) or 1.0
    order = np.argsort(energy.per_edge)[::-1][:top_k]
    rows = []
    for i in order:
        e = sheaf.graph.edges[int(i)]
        row: dict[str, Any] = {
            "edge": int(i),
            "u": e.u,
            "v": e.v,
            "kind": e.kind,
            "energy": float(energy.per_edge[i]),
            "share": float(energy.per_edge[i] / total),
        }
        if labels:
            row["u_label"] = labels[e.u] if e.u < len(labels) else None
            row["v_label"] = labels[e.v] if e.v < len(labels) else None
        rows.append(row)
    return rows


def components_summary(graph: SheafGraph) -> list[dict[str, Any]]:
    """Connected-component summary used to sanity-check the base space."""
    comps = connected_components(graph)
    return [
        {"size": len(c), "nodes": c, "is_clique": _is_clique(graph, c)} for c in comps
    ]


def _is_clique(graph: SheafGraph, nodes: Sequence[int]) -> bool:
    if len(nodes) < 2:
        return True
    adj = graph.neighbours()
    s = set(nodes)
    required = len(s) * (len(s) - 1) // 2
    present = sum(1 for u in s for v in adj[u] if v in s and v > u)
    return present == required
