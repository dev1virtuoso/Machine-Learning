"""Signed sheaves and cycle frustration.

For a sheaf whose restriction maps are ``sigma_e * I`` with
``sigma_e in {+1, -1}`` -- the natural structure on a graph of claims linked by
"same assertion" (+1) or "negated assertion" (-1) relations -- the first
cohomology group is **signal dependent**:

* a global section exists iff every cycle has positive sign product;
* a cycle with negative product is *frustrated*: no non-zero compatible
  assignment exists around it, so ``H^0 = 0`` and ``H^1 != 0``;
* the dimension of the frustration space equals the number of independent
  frustrated cycles, which is at most the first Betti number of the graph.

This gives SheafScope a *genuine* cohomological obstruction (not merely a
topological invariant of the cover): logical contradictions in a cycle of
aligned claims are exactly frustrated cycles.  The classic result is balance
theory (Harary); here it is used as an executable diagnostic.

The check is a linear-time BFS over a spanning forest and is therefore free
relative to the model forward passes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class SignedBalance:
    """Result of the signed-cycle analysis."""

    balanced: bool
    n_frustrated_cycles: int
    potentials: np.ndarray
    frustrated_edges: list[int] = field(default_factory=list)
    n_edges: int = 0
    n_nodes: int = 0
    betti_1: int = 0

    @property
    def frustration_index(self) -> float:
        """Fraction of independent cycles that are frustrated, in [0, 1]."""
        if self.betti_1 <= 0:
            return 0.0
        return float(min(1.0, self.n_frustrated_cycles / self.betti_1))

    def to_dict(self) -> dict:
        return {
            "balanced": self.balanced,
            "n_frustrated_cycles": self.n_frustrated_cycles,
            "frustration_index": self.frustration_index,
            "frustrated_edges": list(self.frustrated_edges),
            "n_edges": self.n_edges,
            "n_nodes": self.n_nodes,
            "betti_1": self.betti_1,
        }


def signed_balance(
    n_nodes: int,
    edges: Sequence[tuple[int, int, int | float]],
) -> SignedBalance:
    """Detect frustrated cycles in a signed graph.

    Parameters
    ----------
    n_nodes:
        Number of nodes.
    edges:
        ``(u, v, sign)`` with ``sign`` in ``{+1, -1}``.  ``+1`` means the two
        endpoints are asserted to agree, ``-1`` that they are asserted to be
        negations of one another.
    """
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    signs: list[int] = []
    for i, (u, v, s) in enumerate(edges):
        if not (0 <= u < n_nodes and 0 <= v < n_nodes) or u == v:
            raise ValueError(f"invalid signed edge {i}: ({u}, {v})")
        sign = 1 if float(s) >= 0 else -1
        signs.append(sign)
        adj[u].append((v, i, sign))
        adj[v].append((u, i, sign))

    potentials = np.zeros(n_nodes, dtype=np.int8)
    seen = np.zeros(n_nodes, dtype=bool)
    tree_edges: set[int] = set()
    for root in range(n_nodes):
        if seen[root]:
            continue
        potentials[root] = 1
        seen[root] = True
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for nxt, eid, sign in adj[node]:
                expected = potentials[node] * sign
                if not seen[nxt]:
                    seen[nxt] = True
                    potentials[nxt] = expected
                    tree_edges.add(eid)
                    queue.append(nxt)

    frustrated: list[int] = []
    for i, (u, v, _s) in enumerate(edges):
        if i in tree_edges:
            continue
        # Non-tree edge closes an independent cycle; it is frustrated when the
        # potential it induces disagrees with its own sign.
        if potentials[u] * potentials[v] * (signs[i]) < 0:
            frustrated.append(i)

    b1 = len(edges) - n_nodes + _n_components(n_nodes, edges)
    return SignedBalance(
        balanced=len(frustrated) == 0,
        n_frustrated_cycles=len(frustrated),
        potentials=potentials,
        frustrated_edges=frustrated,
        n_edges=len(edges),
        n_nodes=n_nodes,
        betti_1=max(0, int(b1)),
    )


def _n_components(n_nodes: int, edges: Sequence[tuple[int, int, int | float]]) -> int:
    parent = list(range(n_nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v, _s in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
    return len({find(i) for i in range(n_nodes)})
