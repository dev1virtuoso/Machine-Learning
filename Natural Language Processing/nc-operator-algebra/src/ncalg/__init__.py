"""NCALG: non-commutative operator algebras for compositional semantics.

The package treats a word as an element of a finite-dimensional associative
algebra ``A`` and a phrase as the *ordered product* of its words.  Composition
is therefore non-commutative by construction: reversing a phrase reverses the
product.  A faithful representation ``rho: A -> End(V)`` supplies the vector
space in which semantics is read out (a GNS-style matrix coefficient), while
the algebra itself carries word order.

Quick tour::

    from ncalg.algebras import build_algebra

    A = build_algebra("s3")              # real group algebra R[S3], dim 6
    U = A.generators()[1]                # a group element
    V = A.generators()[2]
    print(A.inner(A.commutator(U, V), A.commutator(U, V)).sqrt())  # > 0

    W = build_algebra("weyl:q=3")        # finite Weyl algebra, dim 18
    U, V = W.weyl_generators()
    print(W.inner(W.commutator(U, V), W.commutator(U, V)).sqrt())  # sqrt(3)
"""

from ncalg.algebras import Algebra, build_algebra
from ncalg.version import __version__

__all__ = ["Algebra", "build_algebra", "__version__"]
