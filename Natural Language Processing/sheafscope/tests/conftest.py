"""Shared helpers for the SheafScope numerical-core test suite.

Everything here is synthetic and deterministic: no model, no network, no torch.
The helpers only build small combinatorial sites (graphs) or seeded data so the
mathematics in each test module can be checked exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

from sheafscope.analysis.calibration import Calibration
from sheafscope.core.types import Edge, SheafGraph


def make_path_graph(n: int, *, kind: str = "generic", weight: float = 1.0) -> SheafGraph:
    """Path graph ``0 - 1 - ... - (n-1)`` with ``n`` nodes."""
    if n < 1:
        raise ValueError("a path needs at least one node")
    edges = [Edge(i, i + 1, kind=kind, weight=weight) for i in range(n - 1)]
    return SheafGraph(n_nodes=n, edges=edges, name=f"path{n}")


def make_cycle_graph(n: int, *, weight: float = 1.0) -> SheafGraph:
    """Cycle graph ``C_n`` (``n >= 3``)."""
    if n < 3:
        raise ValueError("a cycle needs at least three nodes")
    edges = [Edge(i, (i + 1) % n, weight=weight) for i in range(n)]
    return SheafGraph(n_nodes=n, edges=edges, name=f"cycle{n}")


def make_complete_graph(n: int, *, weight: float = 1.0) -> SheafGraph:
    """Complete graph ``K_n``."""
    edges = [Edge(i, j, weight=weight) for i in range(n) for j in range(i + 1, n)]
    return SheafGraph(n_nodes=n, edges=edges, name=f"complete{n}")


def random_unit_vectors(n: int, dim: int, *, seed: int = 0) -> np.ndarray:
    """``(n, dim)`` array whose rows are independent random unit vectors."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture()
def tmp_calibration(tmp_path):
    """A fitted conformal calibration saved to a temporary JSON artefact."""
    rng = np.random.default_rng(0)
    reference = np.sort(rng.uniform(0.05, 0.6, size=100))
    cal = Calibration.conformal(reference, metadata={"model": "synthetic/test"})
    path = tmp_path / "calibration.json"
    cal.save(path)
    return path
