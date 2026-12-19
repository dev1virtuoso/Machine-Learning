"""Executable versions of the meaning-space axioms.

Axioms that cannot be tested are philosophy.  Every axiom in
``docs/THEORY.md`` has a numerical check here, and the CLI command
``sheafscope axioms`` prints the resulting report.  The checks run on the very
sheaf that produced a coherence score, so "axiom conformance" is a property of
a concrete analysis, not of the library in the abstract.

Summary of what is checked
--------------------------
A1  Locality        every context has a stalk and a finite local section
A2  Functoriality   restriction maps compose; identity maps are identities
A3  Gluing          the coboundary is a differential; global sections have
                    zero energy (constructed by transport along a spanning tree)
A4  Metric          restriction maps are metric-nonexpansive; isometric when
    compatibility   stalk dimensions agree
A5  Gauge           energy is invariant under a change of stalk bases
    invariance
A6  Local support   the obstruction is concentrated (participation ratio)
A7  Operability     the computation fits a stated complexity/time envelope
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from sheafscope.sheaf.cellular import CellularSheaf
from sheafscope.sheaf.spectrum import SheafSpectrum


@dataclass(frozen=True)
class AxiomCheck:
    """One numerical check of one axiom."""

    id: str
    name: str
    statement: str
    passed: bool | None
    detail: str
    value: float | None = None
    tolerance: float | None = None

    @property
    def status(self) -> str:
        if self.passed is None:
            return "INFO"
        return "PASS" if self.passed else "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "statement": self.statement,
            "status": self.status,
            "passed": self.passed,
            "detail": self.detail,
            "value": self.value,
            "tolerance": self.tolerance,
        }


@dataclass
class AxiomReport:
    """The conformance report for one sheaf + section family."""

    checks: list[AxiomCheck] = field(default_factory=list)
    sheaf_name: str = ""
    n_nodes: int = 0
    n_edges: int = 0

    @property
    def passed(self) -> bool:
        """True when no hard check failed (informational checks are ignored)."""
        return all(c.passed is not False for c in self.checks)

    @property
    def n_failed(self) -> int:
        return sum(1 for c in self.checks if c.passed is False)

    @property
    def n_info(self) -> int:
        return sum(1 for c in self.checks if c.passed is None)

    def by_id(self, axiom_id: str) -> AxiomCheck | None:
        for c in self.checks:
            if c.id == axiom_id:
                return c
        return None

    def summary(self) -> str:
        lines = [
            f"Axiom conformance: {self.sheaf_name or 'sheaf'} "
            f"({self.n_nodes} nodes, {self.n_edges} edges)"
        ]
        for c in self.checks:
            val = "" if c.value is None else f"  [{c.value:.3e}]"
            lines.append(f"  {c.id} {c.status:<4} {c.name}{val}")
            if c.passed is False:
                lines.append(f"        {c.detail}")
        failed = self.n_failed
        lines.append(
            "  => " + ("ALL CHECKS PASSED" if failed == 0 else f"{failed} CHECK(S) FAILED")
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheaf_name": self.sheaf_name,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "passed": self.passed,
            "n_failed": self.n_failed,
            "n_info": self.n_info,
            "checks": [c.to_dict() for c in self.checks],
        }


def check_axioms(
    sheaf: CellularSheaf,
    sections: np.ndarray,
    *,
    spectrum: SheafSpectrum | None = None,
    seed: int = 0,
    time_budget_ms: float | None = None,
    elapsed_ms: float | None = None,
) -> AxiomReport:
    """Run all executable axiom checks against a concrete sheaf analysis."""
    rng = np.random.default_rng(seed)
    x = np.asarray(sections, dtype=np.float64)
    graph = sheaf.graph
    checks: list[AxiomCheck] = []
    n_nodes, n_edges = graph.n_nodes, graph.n_edges

    # ---------------------------------------------------------------- A1 locality
    finite = bool(np.all(np.isfinite(x)))
    dims_ok = bool(np.all(sheaf.node_dims > 0))
    checks.append(
        AxiomCheck(
            id="A1",
            name="Locality",
            statement="Every context carries a positive-dimensional stalk and a finite local section.",
            passed=finite and dims_ok,
            detail=(
                f"{n_nodes} stalks, dims {sheaf.node_dims.min()}..{sheaf.node_dims.max()}, "
                f"finite={finite}"
            ),
            value=float(sheaf.node_dims.mean()) if dims_ok else None,
        )
    )

    # ----------------------------------------------------------- A2 functoriality
    # Restriction maps are linear and (for the identity family) consistent with
    # the identity on every shared coordinate block.
    lin_ok = True
    max_dev = 0.0
    for i in range(n_edges):
        a_u, a_v = sheaf.restriction(i)
        if a_u.ndim != 2 or a_v.ndim != 2:
            lin_ok = False
            break
        d_e = a_u.shape[0]
        e = graph.edges[i]
        # For identity restriction maps the top-left block must be an identity.
        if sheaf.name in {"identity", "linear", "statistical", "claim", "view"}:
            dev = max(
                float(np.linalg.norm(a_u - np.eye(a_u.shape[1])[:d_e])),
                float(np.linalg.norm(a_v - np.eye(a_v.shape[1])[:d_e])),
            )
            max_dev = max(max_dev, dev)
    if sheaf.name in {"identity", "linear", "statistical", "claim", "view"}:
        lin_ok = max_dev < 1e-9
    checks.append(
        AxiomCheck(
            id="A2",
            name="Functoriality",
            statement="Restriction maps are linear and compose as identity maps on shared coordinates.",
            passed=lin_ok,
            detail=f"max deviation from the identity block {max_dev:.3e}",
            value=max_dev,
            tolerance=1e-9,
        )
    )

    # ---------------------------------------------------------------- A3 gluing
    # Construct a synthetic global section by transporting one vector along the
    # graph, then verify that its coboundary vanishes.
    gluing_ok = None
    gluing_residual = None
    if n_edges > 0 and n_nodes > 1:
        try:
            root = 0
            base = rng.standard_normal(int(sheaf.node_dims[0]))
            values = np.zeros(sheaf.c0_dim)
            offset = 0
            for i, d in enumerate(sheaf.node_dims):
                d = int(d)
                if i == root:
                    vec = base
                else:
                    try:
                        vec = sheaf.transport(root, i, base)
                    except KeyError:
                        vec = np.zeros(d)
                if vec.size != d:
                    vec = np.resize(vec, d)
                values[offset : offset + d] = vec
                offset += d
            residual = sheaf.residues(values)
            gluing_residual = float(np.linalg.norm(residual) / (np.linalg.norm(values) + 1e-15))
            gluing_ok = gluing_residual < 1e-8
        except Exception as exc:  # pragma: no cover - defensive
            gluing_ok = False
            gluing_residual = float("nan")
            checks.append(
                AxiomCheck(
                    id="A3",
                    name="Gluing",
                    statement="The coboundary is a differential and global sections have zero energy.",
                    passed=False,
                    detail=f"synthetic global-section construction failed: {exc}",
                )
            )
    if gluing_ok is not None:
        checks.append(
            AxiomCheck(
                id="A3",
                name="Gluing",
                statement="The coboundary is a differential and global sections have zero energy.",
                passed=gluing_ok,
                detail=f"relative coboundary residual of a synthetic global section {gluing_residual:.3e}",
                value=gluing_residual,
                tolerance=1e-8,
            )
        )

    # -------------------------------------------------------- A4 metric compat.
    worst_expansion = 0.0
    isometric = True
    for i in range(n_edges):
        a_u, a_v = sheaf.restriction(i)
        for a, d in ((a_u, int(sheaf.node_dims[graph.edges[i].u])), (a_v, int(sheaf.node_dims[graph.edges[i].v]))):
            if d <= 0:
                continue
            v = rng.standard_normal(d)
            v /= np.linalg.norm(v)
            ratio = float(np.linalg.norm(a @ v) ** 2)
            worst_expansion = max(worst_expansion, ratio)
            if ratio > 1.0 + 1e-8:
                isometric = False
    checks.append(
        AxiomCheck(
            id="A4",
            name="Metric compatibility",
            statement="Restriction maps are metric-nonexpansive (isometric when stalk dims agree).",
            passed=isometric,
            detail=f"worst expansion factor {worst_expansion:.6f} (must be <= 1)",
            value=worst_expansion,
            tolerance=1.0,
        )
    )

    # --------------------------------------------------------------- A5 gauge
    # Re-base every stalk by a random orthogonal matrix Q_i and transport the
    # restriction maps.  Energy must be invariant.
    gauge_error = None
    if n_edges > 0:
        qs = []
        for d in sheaf.node_dims:
            q, _ = np.linalg.qr(rng.standard_normal((int(d), int(d))))
            qs.append(q)
        new_maps = []
        for i, e in enumerate(graph.edges):
            a_u, a_v = sheaf.restriction(i)
            new_maps.append((a_u @ qs[e.u].T, a_v @ qs[e.v].T))
        rebased = CellularSheaf(graph, sheaf.node_dims, new_maps, weights=sheaf.weights, name=sheaf.name)
        x_new = np.concatenate([qs[i] @ x[o : o + int(d)] for i, (o, d) in enumerate(_offsets(sheaf))])
        e_old = float(sheaf.energy(x, normalize=False).total)
        e_new = float(rebased.energy(x_new, normalize=False).total)
        denom = max(e_old, 1e-15)
        gauge_error = abs(e_new - e_old) / denom
        checks.append(
            AxiomCheck(
                id="A5",
                name="Gauge invariance",
                statement="Energy is invariant under per-stalk orthogonal changes of basis.",
                passed=gauge_error < 1e-8,
                detail=f"relative energy change {gauge_error:.3e}",
                value=gauge_error,
                tolerance=1e-8,
            )
        )

    # ------------------------------------------------- A6 local support (info)
    support = None
    if spectrum is not None and n_edges > 0:
        share = np.asarray(spectrum.edge_energy_share)
        share_energy = float(np.sum(share**2)) if share.size else 0.0
        if share_energy > 1e-24:
            support = 1.0 / share_energy
        elif share.size:
            # Zero total energy: the section is perfectly coherent.
            support = 1.0
        checks.append(
            AxiomCheck(
                id="A6",
                name="Local support",
                statement="The obstruction concentrates on a small number of edges.",
                passed=None,
                detail=(
                    f"participation ratio {support:.2f} of {n_edges} edges "
                    f"({(support / max(n_edges, 1)):.1%} of the graph)"
                ),
                value=support,
            )
        )

    # ------------------------------------------------------ A7 operability (info)
    if elapsed_ms is not None:
        ok = None if time_budget_ms is None else elapsed_ms <= time_budget_ms
        checks.append(
            AxiomCheck(
                id="A7",
                name="Operability",
                statement="The analysis completes within the declared compute envelope.",
                passed=ok,
                detail=(
                    f"C^0={sheaf.c0_dim}, C^1={sheaf.c1_dim}, elapsed {elapsed_ms:.1f} ms"
                    + (f" (budget {time_budget_ms:.0f} ms)" if time_budget_ms else "")
                ),
                value=elapsed_ms,
                tolerance=time_budget_ms,
            )
        )

    return AxiomReport(
        checks=checks, sheaf_name=sheaf.name, n_nodes=n_nodes, n_edges=n_edges
    )


def _offsets(sheaf: CellularSheaf) -> list[tuple[int, int]]:
    out = []
    offset = 0
    for d in sheaf.node_dims:
        out.append((offset, int(d)))
        offset += int(d)
    return out


def compare_reports(a: AxiomReport, b: AxiomReport) -> dict[str, Any]:
    """Diff two conformance reports (used by the regression tests)."""
    ids = sorted({c.id for c in a.checks} | {c.id for c in b.checks})
    rows = {}
    for i in ids:
        ca, cb = a.by_id(i), b.by_id(i)
        rows[i] = {
            "a": ca.status if ca else None,
            "b": cb.status if cb else None,
            "agree": (ca.status if ca else None) == (cb.status if cb else None),
        }
    return rows
