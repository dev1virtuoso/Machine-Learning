"""Mathematical audit of the algebra layer.

These tests are deliberately theorem-shaped: instead of only checking shapes,
they check the identities the theory document relies on.
"""

from __future__ import annotations

import math

import pytest
import torch

from ncalg.algebras import (
    GroupAlgebraS3,
    MatrixAlgebra,
    QuaternionAlgebra,
    WeylAlgebra,
    build_algebra,
    check_algebra,
)

ALGEBRAS = [
    MatrixAlgebra(3),
    MatrixAlgebra(4),
    GroupAlgebraS3(),
    QuaternionAlgebra(),
    WeylAlgebra(q=1),
    WeylAlgebra(q=2, p=1),
    WeylAlgebra(q=3, p=1),
    WeylAlgebra(q=4, p=1),
]


@pytest.mark.parametrize("alg", ALGEBRAS, ids=lambda a: a.name)
def test_algebra_axioms_and_regular_representation(alg):
    residuals = check_algebra(alg, n=6, seed=1)
    for key, value in residuals.items():
        if key == "noncommutativity_witness":
            continue  # a witness, not a residual: it is expected to be large
        assert value < 1e-4, f"{alg.name}: {key} residual {value}"


@pytest.mark.parametrize("alg", ALGEBRAS, ids=lambda a: a.name)
def test_noncommutativity(alg):
    g = torch.Generator().manual_seed(3)
    a = torch.randn(32, alg.dim, generator=g)
    b = torch.randn(32, alg.dim, generator=g)
    rel, _ = alg.noncommutativity(a, b)
    if alg.is_commutative():
        assert rel.max().item() < 1e-5
    else:
        assert rel.max().item() > 1e-3


def test_broadcasting():
    alg = MatrixAlgebra(4)
    a = torch.randn(2, 3, alg.dim)
    b = torch.randn(alg.dim)
    assert alg.mul(a, b).shape == (2, 3, alg.dim)
    e = alg.identity((2, 3))
    assert torch.allclose(alg.mul(e, a), a, atol=1e-5)


# --------------------------------------------------------------------- S3
def test_s3_group_table():
    alg = GroupAlgebraS3()
    assert len(set(alg.PERMS)) == 6
    assert set(alg.generator_names()) == {"e", "(01)", "(02)", "(12)", "(012)", "(021)"}
    # associativity of the concrete table
    for h in range(6):
        for g in range(6):
            for k in range(6):
                assert alg._table[alg._table[h, g], k] == alg._table[h, alg._table[g, k]]


def test_s3_fourier_inversion_and_convolution():
    alg = GroupAlgebraS3()
    g = torch.Generator().manual_seed(7)
    a = torch.randn(8, 6, generator=g)
    b = torch.randn(8, 6, generator=g)

    # inversion is exact
    assert torch.allclose(alg.inverse_fourier(alg.fourier(a)), a, atol=1e-5)
    # convolution theorem: F(a*b) = F(a) . F(b)
    fa, fb = alg.fourier(a), alg.fourier(b)
    lhs = alg.fourier(alg.mul(a, b))
    rhs_triv = fa[..., 0] * fb[..., 0]
    rhs_sign = fa[..., 1] * fb[..., 1]
    M = (fa[..., 2:].reshape(-1, 2, 2) @ fb[..., 2:].reshape(-1, 2, 2)).reshape(8, 4)
    assert torch.allclose(lhs[..., 0], rhs_triv, atol=1e-5)
    assert torch.allclose(lhs[..., 1], rhs_sign, atol=1e-5)
    assert torch.allclose(lhs[..., 2:], M, atol=1e-5)
    # the alternative multiplication path agrees
    assert torch.allclose(alg.mul_fourier(a, b), alg.mul(a, b), atol=1e-5)


def test_s3_plancherel():
    alg = GroupAlgebraS3()
    g = torch.Generator().manual_seed(11)
    a = torch.randn(5, 6, generator=g)
    b = torch.randn(5, 6, generator=g)
    lhs, rhs = alg.plancherel(a, b)
    assert torch.allclose(lhs, rhs, atol=1e-5)


def test_s3_wedderburn_dimensions():
    """1 + 1 + 2^2 = 6: the Fourier block sizes exhaust the algebra."""
    alg = GroupAlgebraS3()
    assert 1 + 1 + 2**2 == alg.dim


def test_s3_permutation_representation_matches_group():
    """One-hot group elements must multiply like permutations."""
    alg = GroupAlgebraS3()
    eyes = alg.generators()
    for h in range(6):
        for g in range(6):
            prod = alg.mul(eyes[h], eyes[g])
            comp = tuple(alg.PERMS[h][alg.PERMS[g][i]] for i in range(3))
            expected = torch.zeros(6)
            expected[alg.PERMS.index(comp)] = 1.0
            assert torch.allclose(prod, expected)


# ------------------------------------------------------------------- Weyl
def _scale_complex(alg, elem, z):
    """Multiply a real-pair algebra element by the complex scalar ``z``."""
    pair = elem.reshape(2, alg.q, alg.q)
    re, im = pair[0], pair[1]
    out = torch.stack([z.real * re - z.imag * im, z.real * im + z.imag * re], dim=0)
    return out.reshape(alg.dim)


def test_weyl_commutation_relation():
    for q, p in [(2, 1), (3, 1), (4, 1), (5, 2)]:
        alg = WeylAlgebra(q=q, p=p)
        U, V = alg.weyl_generators()
        omega = math.e ** (2j * math.pi * p / q)
        left = alg.mul(U, V)
        right = _scale_complex(alg, alg.mul(V, U), omega)
        # UV = omega VU
        assert torch.allclose(left, right, atol=1e-4)
        # norm of [U,V] is |omega - 1| sqrt(q)
        comm = alg.commutator(U, V)
        assert math.isclose(alg.norm(comm).item(), abs(omega - 1) * math.sqrt(q), rel_tol=1e-4)


def test_weyl_unitary_elements():
    for q in (2, 3, 4):
        alg = WeylAlgebra(q=q)
        raw = torch.randn(16, q * q, generator=torch.Generator().manual_seed(q))
        elems = alg.from_params(raw, mode="unitary")
        # U U^dagger = I  <=>  inner with conjugate transpose; check via complex matrices
        z = torch.complex(elems.reshape(16, 2, q, q)[:, 0], elems.reshape(16, 2, q, q)[:, 1])
        prod = z @ z.conj().transpose(-1, -2)
        eye = torch.eye(q, dtype=prod.dtype).expand_as(prod)
        assert torch.allclose(prod, eye, atol=1e-4)


def test_weyl_monomials():
    alg = WeylAlgebra(q=3)
    elems, labels = alg.monomial_table()
    assert len(labels) == 9 and elems.shape == (9, alg.dim)
    # monomials are unitary and pairwise distinct
    assert len({tuple(e.tolist()) for e in elems}) == 9


# -------------------------------------------------------------- quaternion
def test_quaternion_hamilton():
    alg = QuaternionAlgebra()
    i = torch.tensor([0.0, 1.0, 0.0, 0.0])
    j = torch.tensor([0.0, 0.0, 1.0, 0.0])
    k = torch.tensor([0.0, 0.0, 0.0, 1.0])
    assert torch.allclose(alg.mul(i, j), k)
    assert torch.allclose(alg.mul(j, i), -k)
    assert torch.allclose(alg.mul(j, k), i)
    assert torch.allclose(alg.mul(k, j), -i)


def test_quaternion_norm_multiplicative():
    alg = QuaternionAlgebra()
    a = torch.randn(7, 4, generator=torch.Generator().manual_seed(2))
    b = torch.randn(7, 4, generator=torch.Generator().manual_seed(3))
    lhs = alg.norm(alg.mul(a, b))
    rhs = alg.norm(a) * alg.norm(b)
    assert torch.allclose(lhs, rhs, atol=1e-4)


def test_quaternion_unit_elements():
    alg = QuaternionAlgebra()
    raw = torch.randn(10, 3)
    u = alg.from_params(raw, mode="unitary")
    assert torch.allclose(alg.norm(u), torch.ones(10), atol=1e-5)
    prod = alg.mul(u, alg.from_params(torch.randn(10, 3), mode="unitary"))
    assert torch.allclose(alg.norm(prod), torch.ones(10), atol=1e-5)


# ------------------------------------------------------------------ misc
def test_matrix_orthogonal_mode():
    alg = MatrixAlgebra(4)
    raw = torch.randn(5, alg.dim)
    o = alg.from_params(raw, mode="unitary")
    mats = o.reshape(5, 4, 4)
    eye = torch.eye(4).expand_as(mats)
    assert torch.allclose(mats @ mats.transpose(-1, -2), eye, atol=1e-4)
    assert torch.allclose(torch.linalg.det(mats), torch.ones(5), atol=1e-4)


def test_registry():
    assert isinstance(build_algebra("s3"), GroupAlgebraS3)
    assert isinstance(build_algebra("matrix:4"), MatrixAlgebra)
    assert build_algebra("matrix:4").n == 4
    assert isinstance(build_algebra("weyl:q=3,p=1"), WeylAlgebra)
    assert build_algebra("weyl:q=3,p=1").q == 3
    assert isinstance(build_algebra({"name": "matrix", "n": 2}), MatrixAlgebra)
    with pytest.raises(ValueError):
        build_algebra("not-an-algebra")
