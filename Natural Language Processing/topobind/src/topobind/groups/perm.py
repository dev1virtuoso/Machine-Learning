"""Permutation groups: S_n and A_n as concrete subgroups of Sym(n).

Elements are tuples ``(p[0], ..., p[n-1])`` where ``p[i]`` is the image of ``i``.
Multiplication is composition: ``(a * b)[i] = a[b[i]]``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from math import gcd

from ..errors import GroupError
from .core import Element, FiniteGroup


def perm_identity(n: int) -> Element:
    """Identity permutation on ``n`` points."""
    return tuple(range(n))


def perm_mul(a: Sequence[int], b: Sequence[int]) -> Element:
    """Composition ``a . b`` (apply ``b`` first)."""
    if len(a) != len(b):
        raise GroupError("permutations must have the same degree")
    return tuple(a[b[i]] for i in range(len(b)))


def perm_inv(p: Sequence[int]) -> Element:
    """Inverse permutation."""
    out = [0] * len(p)
    for i, pi in enumerate(p):
        out[pi] = i
    return tuple(out)


def perm_from_cycles(cycles: Sequence[Sequence[int]], n: int) -> Element:
    """Build a permutation from disjoint cycles."""
    p = list(range(n))
    for cyc in cycles:
        k = len(cyc)
        for j in range(k):
            p[cyc[j]] = cyc[(j + 1) % k]
    return tuple(p)


def perm_cycles(p: Sequence[int]) -> list[list[int]]:
    """Decompose a permutation into disjoint cycles (excluding fixed points)."""
    n = len(p)
    seen = [False] * n
    out: list[list[int]] = []
    for i in range(n):
        if seen[i]:
            continue
        cyc: list[int] = []
        j = i
        while not seen[j]:
            seen[j] = True
            cyc.append(j)
            j = p[j]
        if len(cyc) > 1:
            out.append(cyc)
    return out


def perm_sign(p: Sequence[int]) -> int:
    """Parity: ``+1`` for even, ``-1`` for odd permutations."""
    n = len(p)
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if p[i] > p[j]:
                inversions += 1
    return 1 if inversions % 2 == 0 else -1


def perm_order(p: Sequence[int]) -> int:
    """Order of a permutation (lcm of cycle lengths)."""
    order = 1
    for cyc in perm_cycles(p):
        order = order * len(cyc) // gcd(order, len(cyc))
    return order


def permutation_group(
    generators: Sequence[Sequence[int]],
    n: int,
    name: str,
) -> FiniteGroup:
    """Closure of the given permutations under composition."""
    gens = [tuple(int(x) for x in g) for g in generators]
    ident = perm_identity(n)
    closure: set[Element] = {ident}
    frontier = [ident]
    while frontier:
        a = frontier.pop()
        for g in gens:
            c = perm_mul(a, g)
            if c not in closure:
                closure.add(c)
                frontier.append(c)
    elements = tuple(sorted(closure))
    return FiniteGroup.from_mul(
        name,
        elements,
        perm_mul,
        ident,
        {"family": "permutation", "degree": n, "generators": [list(g) for g in gens]},
    )


def symmetric_group(n: int) -> FiniteGroup:
    """The full symmetric group ``S_n`` (order ``n!``; ``n <= 6`` recommended)."""
    if n < 1:
        raise GroupError("n must be positive")
    if n > 7:
        raise GroupError("refusing to materialise S_n for n > 7 (order > 5040)")
    elements = tuple(sorted(itertools.permutations(range(n))))
    name = f"S{n}"
    return FiniteGroup.from_mul(
        name, elements, perm_mul, perm_identity(n), {"family": "symmetric", "degree": n}
    )


def alternating_group(n: int) -> FiniteGroup:
    """The alternating group ``A_n`` (even permutations; order ``n!/2``)."""
    if n < 3:
        raise GroupError("alternating groups are defined for n >= 3")
    elements = tuple(p for p in itertools.permutations(range(n)) if perm_sign(p) == 1)
    name = f"A{n}"
    return FiniteGroup.from_mul(
        name, elements, perm_mul, perm_identity(n), {"family": "alternating", "degree": n}
    )
