"""Spectral analysis of the sheaf Laplacian.

The sheaf Laplacian ``L = delta^T W delta`` is symmetric PSD.  Its spectrum
carries the entire local-to-global story:

* ``ker L   = ker delta = H^0`` -- the space of *global sections*, i.e. meanings
  that glue consistently across every context;
* ``dim H^1 = dim C^1 - rank(delta)`` -- the number of independent gluing
  obstructions;
* the smallest *non-zero* eigenvalue (the spectral gap) measures how strongly
  the first inconsistent mode is penalised;
* the Rayleigh quotient of a local-section family measures how much of it is
  *not* gluable.

For a section family ``s`` the orthogonal Hodge decomposition is

    C^0 = im(delta^T)  (+)  ker(delta)

so ``P_harm s`` is the nearest globally coherent family in the least-squares
sense.  The residual ``s - P_harm s`` is the part of the meaning that no single
global section can explain -- and its per-node support tells us *which* local
contexts are responsible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sheafscope.core.lanczos import eigen_summary
from sheafscope.core.types import SheafGraph
from sheafscope.sheaf.cellular import CellularSheaf, connected_components


@dataclass(frozen=True)
class SheafSpectrum:
    """Topological/spectral summary of one sheaf + one section family."""

    # Dimensions of the cochain groups.
    c0_dim: int
    c1_dim: int
    h0_dim: int
    h1_dim: int
    betti_1: int
    n_components: int

    # Spectral data.
    lambda_max: float
    spectral_gap: float
    smallest_eigenvalues: np.ndarray
    n_zero_modes: int

    # Signal-dependent summaries.
    residual_energy: float
    section_norm_sq: float
    residual_ratio: float
    h0_fraction: float
    h1_fraction: float
    spectral_entropy: float

    # Harmonic (globally coherent) approximation.
    harmonic_section: np.ndarray
    node_obstruction: np.ndarray
    edge_energy_share: np.ndarray

    method: str = "dense"
    tolerance: float = 1e-8
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def coherence(self) -> float:
        """``1 - h1_fraction``: share of meaning energy that glues globally."""
        return float(np.clip(1.0 - self.h1_fraction, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "c0_dim": self.c0_dim,
            "c1_dim": self.c1_dim,
            "h0_dim": self.h0_dim,
            "h1_dim": self.h1_dim,
            "betti_1": self.betti_1,
            "n_components": self.n_components,
            "lambda_max": self.lambda_max,
            "spectral_gap": self.spectral_gap,
            "smallest_eigenvalues": self.smallest_eigenvalues.tolist(),
            "n_zero_modes": self.n_zero_modes,
            "residual_energy": self.residual_energy,
            "section_norm_sq": self.section_norm_sq,
            "residual_ratio": self.residual_ratio,
            "h0_fraction": self.h0_fraction,
            "h1_fraction": self.h1_fraction,
            "coherence": self.coherence,
            "spectral_entropy": self.spectral_entropy,
            "harmonic_section": self.harmonic_section.tolist(),
            "node_obstruction": self.node_obstruction.tolist(),
            "edge_energy_share": self.edge_energy_share.tolist(),
            "method": self.method,
            "tolerance": self.tolerance,
        }


def _participation_entropy(weights: np.ndarray) -> float:
    """Shannon entropy of a normalised weight vector, in nats."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    total = float(w.sum())
    if total <= 0:
        return 0.0
    p = w / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _graph_laplacian(sheaf: CellularSheaf) -> np.ndarray:
    n = sheaf.graph.n_nodes
    lap = np.zeros((n, n))
    for i, edge in enumerate(sheaf.graph.edges):
        w = float(sheaf.weights[i])
        lap[edge.u, edge.u] += w
        lap[edge.v, edge.v] += w
        lap[edge.u, edge.v] -= w
        lap[edge.v, edge.u] -= w
    return lap


def _closed_form_spectrum(
    sheaf: CellularSheaf,
    x: np.ndarray,
    *,
    tol_scale: float,
) -> SheafSpectrum:
    """Exact spectrum for a uniform identity sheaf: ``L = L_G (x) I_d``.

    The eigenvalues of ``L`` are those of the graph Laplacian, each repeated
    ``d`` times.  The kernel is the space of per-component constant sections, so
    the harmonic projection is the per-component mean and ``h0_fraction`` has a
    closed form.  Cost is ``O(n^3 + n d)`` with ``n`` the number of contexts,
    independent of the stalk dimension -- this is what keeps consumer-grade
    latency flat as the hidden width grows.
    """
    graph = sheaf.graph
    n = graph.n_nodes
    d = int(sheaf.node_dims[0])
    c0_dim, c1_dim = sheaf.c0_dim, sheaf.c1_dim
    lap = _graph_laplacian(sheaf)
    evals, evecs = np.linalg.eigh(0.5 * (lap + lap.T))
    order = np.argsort(evals)
    evals = evals[order].clip(min=0.0)
    evecs = evecs[:, order]
    lambda_max = float(evals[-1]) if evals.size else 0.0
    tol = tol_scale * max(lambda_max, 1e-12)
    n_zero_nodes = int(np.sum(evals <= tol))
    h0_dim = n_zero_nodes * d
    h1_dim = c1_dim - (c0_dim - h0_dim)

    # Per-component means = orthogonal projection onto ker L.
    harmonic = np.zeros_like(x)
    offset = 0
    for comp in connected_components(graph):
        block = np.zeros((len(comp), d))
        for row, node in enumerate(comp):
            block[row] = x[offset + node * d : offset + (node + 1) * d]
        mean = block.mean(axis=0)
        for row, node in enumerate(comp):
            harmonic[offset + node * d : offset + (node + 1) * d] = mean
    obstruction = x - harmonic
    section_norm_sq = float(x @ x)
    harmonic_norm_sq = float(harmonic @ harmonic)
    h0_fraction = harmonic_norm_sq / section_norm_sq if section_norm_sq > 1e-15 else 1.0
    h0_fraction = float(np.clip(h0_fraction, 0.0, 1.0))

    # Gluing energy and residual ratio without forming L.
    residual_energy = 0.0
    for i, edge in enumerate(graph.edges):
        a = x[offset + edge.u * d : offset + (edge.u + 1) * d]
        b = x[offset + edge.v * d : offset + (edge.v + 1) * d]
        residual_energy += float(sheaf.weights[i]) * float(np.sum((a - b) ** 2))
    if section_norm_sq > 1e-15 and lambda_max > 1e-15:
        residual_ratio = residual_energy / (section_norm_sq * lambda_max)
    else:
        residual_ratio = 0.0

    node_obstruction = np.zeros(n)
    for node in range(n):
        node_obstruction[node] = float(
            np.linalg.norm(obstruction[offset + node * d : offset + (node + 1) * d])
        )

    # Smallest eigenvalues of L = eigenvalues of L_G, each repeated d times.
    tiled = np.repeat(evals, d)
    k = tiled.size
    non_zero = tiled[tiled > tol]
    spectral_gap = float(non_zero[0]) if non_zero.size else 0.0

    energy = sheaf.energy(x, normalize=False)
    share = energy.edge_share
    comps = connected_components(graph)
    b1 = graph.n_edges - graph.n_nodes + len(comps)

    return SheafSpectrum(
        c0_dim=c0_dim,
        c1_dim=c1_dim,
        h0_dim=h0_dim,
        h1_dim=int(h1_dim),
        betti_1=int(b1),
        n_components=len(comps),
        lambda_max=lambda_max,
        spectral_gap=spectral_gap,
        smallest_eigenvalues=np.sort(tiled)[: min(k, tiled.size)],
        n_zero_modes=h0_dim,
        residual_energy=residual_energy,
        section_norm_sq=section_norm_sq,
        residual_ratio=float(np.clip(residual_ratio, 0.0, 1.0)),
        h0_fraction=h0_fraction,
        h1_fraction=float(1.0 - h0_fraction),
        spectral_entropy=_participation_entropy(share),
        harmonic_section=harmonic,
        node_obstruction=node_obstruction,
        edge_energy_share=share,
        method="closed_form",
        tolerance=tol,
        extra={"closed_form": True, "graph_eigenvalues": evals.tolist()},
    )


def compute_spectrum(
    sheaf: CellularSheaf,
    sections: np.ndarray,
    *,
    tol_scale: float = 1e-8,
    max_modes: int | None = None,
    method: str = "auto",
) -> SheafSpectrum:
    """Compute the Hodge-theoretic summary of a section family.

    Parameters
    ----------
    sheaf:
        The cellular sheaf.
    sections:
        Stacked ``C^0`` vector (see :meth:`CellularSheaf.pack`).
    tol_scale:
        Relative tolerance for declaring an eigenvalue zero.  The absolute
        tolerance is ``tol_scale * lambda_max``.
    max_modes:
        Number of smallest eigenpairs to retain (default: all kernel modes plus
        the first non-zero mode, capped at 64).
    """
    x = np.asarray(sections, dtype=np.float64)
    if x.size != sheaf.c0_dim:
        raise ValueError(f"expected C^0 vector of length {sheaf.c0_dim}, got {x.size}")
    n = sheaf.c0_dim
    graph: SheafGraph = sheaf.graph

    if sheaf.is_uniform_identity and n > 0 and method in {"auto", "closed_form"}:
        return _closed_form_spectrum(sheaf, x, tol_scale=tol_scale)

    k = max_modes
    if k is None:
        k = min(n, 64)
    k = max(1, min(int(k), n))

    use_dense = method == "dense" or (method == "auto" and n <= 512)
    if use_dense:
        lap = sheaf.laplacian_dense()
        evals, evecs = np.linalg.eigh(0.5 * (lap + lap.T))
        order = np.argsort(evals)
        evals = evals[order]
        evecs = evecs[:, order]
        lambda_max = float(evals[-1]) if evals.size else 0.0
        summary_method = "dense"
    else:
        op = lambda v: sheaf.laplacian_matvec(v)  # noqa: E731
        summary = eigen_summary(op, n, k=k, dense_threshold=0)
        evals = np.asarray(summary["eigenvalues"])
        evecs = np.asarray(summary["eigenvectors"])
        lambda_max = float(summary["lambda_max"])
        summary_method = "krylov"

    tol = tol_scale * max(lambda_max, 1e-12)
    zero_mask = evals <= tol
    n_zero = int(np.sum(zero_mask))
    h0_dim = n_zero
    h1_dim = sheaf.c1_dim - (sheaf.c0_dim - h0_dim)

    eig_k = evals[: min(evals.size, k)]
    non_zero = evals[evals > tol]
    spectral_gap = float(non_zero[0]) if non_zero.size else 0.0

    # Harmonic projection and its complement.
    basis = evecs[:, : max(n_zero, 1)] if evecs.ndim == 2 else evecs.reshape(-1, 1)
    if n_zero == 0 or basis.shape[1] == 0:
        harmonic = np.zeros_like(x)
        obstruction = x.copy()
    else:
        harm_basis = evecs[:, zero_mask]
        harmonic = harm_basis @ (harm_basis.T @ x)
        obstruction = x - harmonic
    section_norm_sq = float(x @ x)
    harmonic_norm_sq = float(harmonic @ harmonic)
    h0_fraction = harmonic_norm_sq / section_norm_sq if section_norm_sq > 1e-15 else 1.0
    h0_fraction = float(np.clip(h0_fraction, 0.0, 1.0))
    residual_energy = float(x @ sheaf.laplacian_matvec(x))
    if section_norm_sq > 1e-15 and lambda_max > 1e-15:
        residual_ratio = float(residual_energy / (section_norm_sq * lambda_max))
    else:
        residual_ratio = 0.0

    # Per-node support of the obstruction (Hodge residual).
    node_obstruction = np.zeros(graph.n_nodes)
    offset = 0
    for i, d in enumerate(sheaf.node_dims):
        d = int(d)
        node_obstruction[i] = float(np.linalg.norm(obstruction[offset : offset + d]))
        offset += d

    energy = sheaf.energy(x, normalize=False)
    share = energy.edge_share

    comps = connected_components(graph)
    b1 = graph.n_edges - graph.n_nodes + len(comps)

    return SheafSpectrum(
        c0_dim=sheaf.c0_dim,
        c1_dim=sheaf.c1_dim,
        h0_dim=h0_dim,
        h1_dim=int(h1_dim),
        betti_1=int(b1),
        n_components=len(comps),
        lambda_max=lambda_max,
        spectral_gap=spectral_gap,
        smallest_eigenvalues=eig_k,
        n_zero_modes=n_zero,
        residual_energy=residual_energy,
        section_norm_sq=section_norm_sq,
        residual_ratio=float(np.clip(residual_ratio, 0.0, 1.0)),
        h0_fraction=h0_fraction,
        h1_fraction=float(1.0 - h0_fraction),
        spectral_entropy=_participation_entropy(share),
        harmonic_section=harmonic,
        node_obstruction=node_obstruction,
        edge_energy_share=share,
        method=summary_method,
        tolerance=tol,
    )


def spectral_bisection(
    sheaf: CellularSheaf, *, seed: int = 0
) -> tuple[np.ndarray, float]:
    """Partition nodes into the two sides of the dominant sheaf inconsistency.

    Returns ``(assignment, cut_energy_ratio)`` where ``assignment`` is a
    ``+1/-1`` vector over nodes.  For a uniform identity sheaf the partition is
    the Fiedler partition of the base graph (computed on the ``n x n`` graph
    Laplacian, not the ``n d`` sheaf Laplacian); in general it is the Fiedler
    vector of the sheaf Laplacian projected to nodes.
    """
    graph = sheaf.graph
    n_nodes = graph.n_nodes
    if sheaf.c0_dim <= 2 or n_nodes < 2:
        return np.ones(n_nodes, dtype=np.int64), 0.0

    if sheaf.is_uniform_identity:
        lap = _graph_laplacian(sheaf)
        evals, evecs = np.linalg.eigh(0.5 * (lap + lap.T))
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
        tol = 1e-8 * max(float(evals[-1]), 1e-12)
        idx = int(np.argmax(evals > tol)) if np.any(evals > tol) else 0
        fiedler = evecs[:, idx]
        assignment = np.where(fiedler >= 0, 1, -1).astype(np.int64)
    else:
        n = sheaf.c0_dim
        if n <= 512:
            lap = sheaf.laplacian_dense()
            evals, evecs = np.linalg.eigh(0.5 * (lap + lap.T))
            order = np.argsort(evals)
            evals, evecs = evals[order], evecs[:, order]
        else:
            from sheafscope.core.lanczos import lanczos_smallest

            op = lambda v: sheaf.laplacian_matvec(v)  # noqa: E731
            evals, evecs = lanczos_smallest(op, n, k=2, seed=seed)
        tol = 1e-8 * max(float(evals[-1]), 1e-12)
        fiedler_idx = int(np.argmax(evals > tol)) if np.any(evals > tol) else 0
        fiedler = evecs[:, fiedler_idx]
        assignment = np.zeros(n_nodes, dtype=np.int64)
        offset = 0
        for i, d in enumerate(sheaf.node_dims):
            d = int(d)
            assignment[i] = 1 if fiedler[offset : offset + d].sum() >= 0 else -1
            offset += d

    if len(set(assignment.tolist())) == 1:
        assignment[-1] = -assignment[-1]
    cut = 0.0
    total = 0.0
    for i, e in enumerate(graph.edges):
        w = float(sheaf.weights[i])
        total += w
        if assignment[e.u] != assignment[e.v]:
            cut += w
    return assignment, (cut / total if total > 0 else 0.0)
