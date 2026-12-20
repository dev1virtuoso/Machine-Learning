"""Finite-dimensional non-commutative algebras used as semantic carriers."""

from ncalg.algebras.base import Algebra, check_algebra
from ncalg.algebras.matrix import MatrixAlgebra
from ncalg.algebras.quaternion import QuaternionAlgebra
from ncalg.algebras.registry import available_algebras, build_algebra
from ncalg.algebras.s3 import GroupAlgebraS3
from ncalg.algebras.weyl import WeylAlgebra

__all__ = [
    "Algebra",
    "MatrixAlgebra",
    "QuaternionAlgebra",
    "GroupAlgebraS3",
    "WeylAlgebra",
    "build_algebra",
    "available_algebras",
    "check_algebra",
]
