"""Fisher-Rao geometry: exact simplex geometry and numerical pullbacks."""

from __future__ import annotations

from .riemannian import CurvatureReport, RiemannianManifold, SimplexPullbackManifold, numerical_jacobian
from .simplex import SimplexGeometry, simplex_floor

__all__ = [
    "SimplexGeometry",
    "simplex_floor",
    "RiemannianManifold",
    "SimplexPullbackManifold",
    "CurvatureReport",
    "numerical_jacobian",
]
