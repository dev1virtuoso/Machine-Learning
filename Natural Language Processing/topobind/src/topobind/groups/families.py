"""Concrete finite-group families used by TopoBind.

Every family is constructed from an exact multiplication law and a closed element
list; no group is ever represented implicitly.  The registry :func:`get_group`
provides stable names for configuration files, the CLI and the HTTP API.
"""

from __future__ import annotations

from ..errors import GroupError
from .core import Element, FiniteGroup
from .perm import alternating_group, symmetric_group

__all__ = [
    "S3",
    "A4",
    "Q8",
    "cyclic_group",
    "dihedral_group",
    "quaternion_group",
    "direct_product",
    "get_group",
    "available_groups",
]


def cyclic_group(n: int) -> FiniteGroup:
    """The cyclic group ``Z_n``; elements are ``(k,)``."""
    if n < 1:
        raise GroupError("cyclic group order must be positive")
    elements = tuple((k,) for k in range(n))
    return FiniteGroup.from_mul(
        f"Z{n}",
        elements,
        lambda a, b: ((a[0] + b[0]) % n,),
        (0,),
        {"family": "cyclic", "order": n},
    )


def dihedral_group(n: int) -> FiniteGroup:
    """The dihedral group ``D_n`` of order ``2n``; elements are ``(k, s)``.

    ``(k, 0)`` is the rotation ``r**k`` and ``(k, 1)`` the reflection ``r**k s``.
    Multiplication follows ``s r = r**-1 s``.
    """
    if n < 3:
        raise GroupError("dihedral group needs n >= 3")
    elements = tuple((k, s) for s in (0, 1) for k in range(n))

    def mul(a: Element, b: Element) -> Element:
        k1, s1 = a
        k2, s2 = b
        sign = -1 if s1 else 1
        return ((k1 + sign * k2) % n, (s1 + s2) % 2)

    return FiniteGroup.from_mul(
        f"D{n}", elements, mul, (0, 0), {"family": "dihedral", "n": n}
    )


def quaternion_group() -> FiniteGroup:
    """The quaternion group ``Q8``; elements are ``i**a j**b`` with ``a in Z4``, ``b in {0,1}``."""
    elements = tuple((a, b) for a in range(4) for b in range(2))

    def mul(x: Element, y: Element) -> Element:
        a1, b1 = x
        a2, b2 = y
        sign = -1 if b1 else 1
        total_b = b1 + b2
        a = (a1 + sign * a2 + 2 * (total_b // 2)) % 4
        b = total_b % 2
        return (a, b)

    return FiniteGroup.from_mul(
        "Q8", elements, mul, (0, 0), {"family": "quaternion"}
    )


def direct_product(g1: FiniteGroup, g2: FiniteGroup, name: str | None = None) -> FiniteGroup:
    """The direct product ``G1 x G2``; elements are index pairs ``(i, j)``."""
    elements: list[Element] = []
    for i in range(len(g1)):
        for j in range(len(g2)):
            elements.append((i, j))

    def mul(x: Element, y: Element) -> Element:
        a = g1.mul(g1.element_at(x[0]), g1.element_at(y[0]))
        b = g2.mul(g2.element_at(x[1]), g2.element_at(y[1]))
        return (g1.index_of(a), g2.index_of(b))

    return FiniteGroup.from_mul(
        name or f"{g1.name}x{g2.name}",
        tuple(elements),
        mul,
        (g1.identity_index, g2.identity_index),
        {"family": "direct_product", "factors": [g1.name, g2.name]},
    )


# --------------------------------------------------------------------------- registry
_CACHE: dict[str, FiniteGroup] = {}


def _registered(name: str) -> FiniteGroup:
    key = name.strip()
    if key in _CACHE:
        return _CACHE[key]
    upper = key.upper().replace(" ", "")
    group: FiniteGroup
    if upper.startswith("S") and upper[1:].isdigit():
        group = symmetric_group(int(upper[1:]))
    elif upper.startswith("A") and upper[1:].isdigit():
        group = alternating_group(int(upper[1:]))
    elif upper.startswith("Z") and upper[1:].isdigit():
        group = cyclic_group(int(upper[1:]))
    elif upper.startswith("D") and upper[1:].isdigit():
        group = dihedral_group(int(upper[1:]))
    elif upper == "Q8":
        group = quaternion_group()
    elif "X" in upper:
        left, right = upper.split("X", 1)
        group = direct_product(_registered(left), _registered(right))
    else:
        raise GroupError(f"unknown group {name!r}; try {available_groups()}")
    _CACHE[name] = group
    return group


def get_group(name: str) -> FiniteGroup:
    """Look up a group by registry name, e.g. ``"S3"``, ``"A4"``, ``"Z6"``, ``"S3xS3"``."""
    return _registered(name)


def available_groups() -> list[str]:
    """Names accepted by :func:`get_group` (built-ins plus parametric patterns)."""
    return ["S3", "S4", "A4", "A5", "Q8", "Z2", "Z3", "Z6", "D3", "D4", "S3xS3"]


S3: FiniteGroup = _registered("S3")
A4: FiniteGroup = _registered("A4")
Q8: FiniteGroup = _registered("Q8")
