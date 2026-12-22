"""Finite-group algebra for TopoBind."""

from __future__ import annotations

from .braid import BraidAction
from .characters import CharacterTable, class_algebra
from .core import Element, FiniteGroup
from .families import (
    A4,
    Q8,
    S3,
    available_groups,
    cyclic_group,
    dihedral_group,
    direct_product,
    get_group,
    quaternion_group,
)
from .perm import (
    alternating_group,
    perm_cycles,
    perm_from_cycles,
    perm_identity,
    perm_inv,
    perm_mul,
    perm_order,
    perm_sign,
    permutation_group,
    symmetric_group,
)
from .quantum_double import AnyonType, QuantumDouble

__all__ = [
    "A4",
    "Q8",
    "S3",
    "AnyonType",
    "BraidAction",
    "CharacterTable",
    "Element",
    "FiniteGroup",
    "QuantumDouble",
    "class_algebra",
    "alternating_group",
    "available_groups",
    "cyclic_group",
    "dihedral_group",
    "direct_product",
    "get_group",
    "perm_cycles",
    "perm_from_cycles",
    "perm_identity",
    "perm_inv",
    "perm_mul",
    "perm_order",
    "perm_sign",
    "permutation_group",
    "quaternion_group",
    "symmetric_group",
]
