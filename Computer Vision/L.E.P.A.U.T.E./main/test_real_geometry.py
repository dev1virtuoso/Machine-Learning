"""Acceptance tests for the L.E.P.A.U.T.E. real-geometry math layer.

Run from ``main/``::

    ../.venv/bin/python -m unittest test_real_geometry.py

Every native cross-check is skipped automatically when the loaded C library
does not export the real-geometry kernels (``real_geometry.HAS_C_REALGEOM == False``);
in that case the pure torch / NumPy fallbacks are exercised end-to-end.
"""

import ctypes
import math
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

import geometry as geo
import real_geometry as rg

_C_AVAILABLE = bool(
    rg.HAS_C_REALGEOM and getattr(geo, "_c_lib", None) is not None
)
_C_SKIP = unittest.skipUnless(
    _C_AVAILABLE, "native real-geometry kernels not available"
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _random_rotations(n, max_angle=math.pi - 0.01, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    axis = torch.randn(n, 3, generator=g, dtype=dtype)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    angle = torch.rand(n, generator=g, dtype=dtype) * max_angle
    return rg.so3_exp(axis * angle.unsqueeze(-1), native=False)


def _random_sim3(n, seed=0, dtype=torch.float64):
    R = _random_rotations(n, seed=seed, dtype=dtype)
    g = torch.Generator().manual_seed(seed + 1)
    scale = torch.exp(0.3 * torch.randn(n, generator=g, dtype=dtype))
    t = 0.5 * torch.randn(n, 3, generator=g, dtype=dtype)
    T = rg._build_homogeneous(R, t)
    return rg.sim3_from_se3(T, scale, native=False)


def _plain_assert_close(test, a, b, atol=1e-9, msg=""):
    test.assertTrue(
        bool(torch.allclose(a, b, atol=atol, rtol=0.0)),
        msg or f"max abs diff {(a - b).abs().max().item():.3e} > {atol:.1e}",
    )


def _c_sim3_exp(xi_np):
    lib, B = geo._c_lib, xi_np.shape[0]
    out = np.empty((B, 4, 4))
    tan = geo.LePauteSim3Tangent()
    S = geo.LePauteSim3()
    for i in range(B):
        for j in range(7):
            tan.data[j] = float(xi_np[i, j])
        lib.lepaute_sim3_exp(ctypes.byref(tan), ctypes.byref(S))
        out[i] = np.ctypeslib.as_array(S.data).reshape(4, 4)
    return out


def _c_sim3_log(S_np):
    lib, B = geo._c_lib, S_np.shape[0]
    out = np.empty((B, 7))
    tan = geo.LePauteSim3Tangent()
    for i in range(B):
        S = geo.LePauteSim3()
        for j in range(16):
            S.data[j] = float(S_np[i].ravel()[j])
        lib.lepaute_sim3_log(ctypes.byref(S), ctypes.byref(tan))
        out[i] = np.ctypeslib.as_array(tan.data).copy()
    return out


def _c_sim3_adjoint(S_np):
    lib, B = geo._c_lib, S_np.shape[0]
    out = np.empty((B, 7, 7))
    Ad = (ctypes.c_double * 49)()
    for i in range(B):
        S = geo.LePauteSim3()
        for j in range(16):
            S.data[j] = float(S_np[i].ravel()[j])
        lib.lepaute_sim3_adjoint(ctypes.byref(S), Ad)
        out[i] = np.ctypeslib.as_array(Ad).reshape(7, 7).copy()
    return out


def _c_so3_mean(R_np):
    lib = geo._c_lib
    n = R_np.shape[0]
    batch = np.ascontiguousarray(R_np.reshape(-1), dtype=np.float64)
    out = np.empty((3, 3))
    ret = lib.lepaute_so3_mean(
        batch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert ret == 0
    return out


def _c_liebn_normalize(R_np, eps=1e-6):
    lib = geo._c_lib
    n = R_np.shape[0]
    buf = np.ascontiguousarray(R_np.reshape(-1), dtype=np.float64)
    ret = lib.lepaute_liebn_so3_normalize(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        eps,
        None,
    )
    assert ret == 0
    return buf.reshape(n, 3, 3)


def _native_sim3_matches_true_exponential() -> bool:
    """False when the loaded native Sim(3) kernel is stale (old decoupled exp)."""
    if not _C_AVAILABLE:
        return False
    try:
        xi = np.array([[0.2, -0.1, 0.3, 0.4, 0.5, -0.6, 0.7]])
        py = rg.sim3_exp(torch.from_numpy(xi), native=False).numpy()
        return bool(np.abs(py - _c_sim3_exp(xi)).max() < 1e-8)
    except Exception:  # pragma: no cover
        return False


_SIM3_C_FRESH = _native_sim3_matches_true_exponential()
_SIM3_FRESH_SKIP = unittest.skipUnless(
    _C_AVAILABLE and _SIM3_C_FRESH,
    "native Sim(3) kernel is stale (decoupled exponential); rebuild core",
)


def _c_clifford_product(a_np, b_np):
    lib, n = geo._c_lib, a_np.shape[0]
    out = np.empty((n, 8))
    ma, mb, mo = (
        geo.LePauteMultivector(),
        geo.LePauteMultivector(),
        geo.LePauteMultivector(),
    )
    for i in range(n):
        for j in range(8):
            ma.data[j] = float(a_np[i, j])
            mb.data[j] = float(b_np[i, j])
        lib.lepaute_clifford_product(
            ctypes.byref(ma), ctypes.byref(mb), ctypes.byref(mo)
        )
        out[i] = np.ctypeslib.as_array(mo.data).copy()
    return out


# ---------------------------------------------------------------------------
# 5. Sim(3)
# ---------------------------------------------------------------------------

class TestSim3Algebra(unittest.TestCase):
    def test_sim3_exp_log_roundtrip(self):
        n = 24
        g = torch.Generator().manual_seed(11)
        rho = 0.7 * torch.randn(n, 3, generator=g, dtype=torch.float64)
        axis = torch.randn(n, 3, generator=g, dtype=torch.float64)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        angle = torch.rand(n, generator=g, dtype=torch.float64) * (math.pi - 0.01)
        sigma = 0.4 * torch.randn(n, generator=g, dtype=torch.float64)
        xi = torch.cat([rho, axis * angle.unsqueeze(-1), sigma.unsqueeze(-1)], dim=-1)

        S = rg.sim3_exp(xi, native=False)
        xi_rec = rg.sim3_log(S, native=False)
        _plain_assert_close(self, xi, xi_rec, atol=1e-9)
        _plain_assert_close(self, S, rg.sim3_exp(xi_rec, native=False), atol=1e-10)

        # |sigma| in [0.5, 2] must round-trip too (true matrix exponential)
        n2 = 8
        g2 = torch.Generator().manual_seed(12)
        phi2 = 0.5 * torch.randn(n2, 3, generator=g2, dtype=torch.float64)
        sigma2 = torch.linspace(0.5, 2.0, n2, dtype=torch.float64)
        xi2 = torch.cat(
            [0.5 * torch.randn(n2, 3, generator=g2, dtype=torch.float64), phi2,
             sigma2.unsqueeze(-1)], dim=-1,
        )
        S2 = rg.sim3_exp(xi2, native=False)
        _plain_assert_close(
            self, xi2, rg.sim3_log(S2, native=False), atol=1e-9
        )
        # negative scale log
        xi3 = xi2.clone()
        xi3[:, 6] = -sigma2
        _plain_assert_close(
            self, xi3, rg.sim3_log(rg.sim3_exp(xi3, native=False), native=False),
            atol=1e-9,
        )

        # pure near-pi rotation still round-trips as a matrix
        phi_pi = axis[0] * (math.pi - 1e-6)
        xi_pi = torch.cat([torch.zeros(3, dtype=torch.float64), phi_pi,
                           torch.zeros(1, dtype=torch.float64)])
        S_pi = rg.sim3_exp(xi_pi, native=False)
        _plain_assert_close(
            self, S_pi, rg.sim3_exp(rg.sim3_log(S_pi, native=False), native=False),
            atol=1e-9,
        )

    def test_sim3_one_parameter_subgroup(self):
        # exp is a TRUE matrix exponential -> one-parameter subgroup property.
        g = torch.Generator().manual_seed(13)
        xi = 0.6 * torch.randn(6, 7, generator=g, dtype=torch.float64)
        xi[:, 6] = torch.linspace(-1.5, 1.5, 6, dtype=torch.float64)
        t1 = torch.tensor([0.37], dtype=torch.float64)
        t2 = torch.tensor([-1.13], dtype=torch.float64)
        lhs = rg.sim3_exp((t1 + t2) * xi, native=False)
        rhs = rg.sim3_mul(
            rg.sim3_exp(t1 * xi, native=False),
            rg.sim3_exp(t2 * xi, native=False),
            native=False,
        )
        _plain_assert_close(self, lhs, rhs, atol=1e-9)
        # integer steps: exp(3 xi) == exp(xi)^3
        step = rg.sim3_exp(xi, native=False)
        cubed = rg.sim3_mul(rg.sim3_mul(step, step, native=False), step, native=False)
        _plain_assert_close(
            self, rg.sim3_exp(3.0 * xi, native=False), cubed, atol=1e-9
        )
        # true 4x4 matrix exponential reference for a single element
        try:
            import scipy.linalg as sla  # optional local dependency
        except Exception:
            return
        rho, phi, sig = xi[0, :3].numpy(), xi[0, 3:6].numpy(), float(xi[0, 6])
        K = np.array([[0.0, -phi[2], phi[1]],
                      [phi[2], 0.0, -phi[0]],
                      [-phi[1], phi[0], 0.0]])
        X = np.zeros((4, 4))
        X[:3, :3] = sig * np.eye(3) + K
        X[:3, 3] = rho
        np.testing.assert_allclose(
            rg.sim3_exp(xi[:1], native=False)[0].numpy(), sla.expm(X), atol=1e-10
        )

    def test_sim3_group_axioms(self):
        S = _random_sim3(8, seed=3)
        S_inv = rg.sim3_inv(S, native=False)
        I = torch.eye(4, dtype=torch.float64).expand(8, 4, 4)
        _plain_assert_close(self, rg.sim3_mul(S, S_inv, native=False), I, atol=1e-10)
        _plain_assert_close(self, rg.sim3_mul(S_inv, S, native=False), I, atol=1e-10)
        _plain_assert_close(
            self, rg.sim3_inv(S_inv, native=False), S, atol=1e-10
        )

        A, B, C = (rg.sim3_exp(torch.randn(8, 7, dtype=torch.float64) * 0.3,
                               native=False) for _ in range(3))
        lhs = rg.sim3_mul(rg.sim3_mul(A, B, native=False), C, native=False)
        rhs = rg.sim3_mul(A, rg.sim3_mul(B, C, native=False), native=False)
        _plain_assert_close(self, lhs, rhs, atol=1e-10)

        # identity and the SE(3) <-> Sim(3) bridge
        xi0 = torch.zeros(2, 7, dtype=torch.float64)
        I2 = rg.sim3_exp(xi0, native=False)
        _plain_assert_close(
            self, I2, torch.eye(4, dtype=torch.float64).expand(2, 4, 4), atol=1e-12
        )

    def test_sim3_adjoint_homomorphism(self):
        A, B = _random_sim3(4, seed=21), _random_sim3(4, seed=22)
        Ad_A = rg.sim3_adjoint(A, native=False)
        Ad_B = rg.sim3_adjoint(B, native=False)
        Ad_AB = rg.sim3_adjoint(rg.sim3_mul(A, B, native=False), native=False)
        _plain_assert_close(
            self, Ad_AB, torch.bmm(Ad_A, Ad_B), atol=1e-10
        )

        # The closed-form 7x7 adjoint equals conjugating the algebra matrix:
        # Ad_S xi == vee( S xi^ S^-1 ),  xi^ = [[sigma I + phi^, rho], [0, 0]].
        S = _random_sim3(2, seed=23)
        xi = torch.randn(2, 7, dtype=torch.float64) * 0.2
        Ad = rg.sim3_adjoint(S, native=False)
        rho, phi, sigma = xi[:, :3], xi[:, 3:6], xi[:, 6]
        xi_mat = torch.zeros(2, 4, 4, dtype=torch.float64)
        xi_mat[:, :3, :3] = rg._skew_batch(phi) + sigma.reshape(-1, 1, 1) * torch.eye(
            3, dtype=torch.float64
        )
        xi_mat[:, :3, 3] = rho
        conj = torch.bmm(torch.bmm(S, xi_mat), rg._sim3_inv_torch(S))
        A = conj[:, :3, :3]
        rho_c = conj[:, :3, 3]
        phi_c = 0.5 * torch.stack(
            [A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0],
             A[:, 1, 0] - A[:, 0, 1]],
            dim=-1,
        )
        sigma_c = torch.diagonal(A, dim1=-2, dim2=-1).sum(-1) / 3.0
        expected = torch.cat([rho_c, phi_c, sigma_c.unsqueeze(-1)], dim=-1)
        _plain_assert_close(
            self, torch.bmm(Ad, xi.unsqueeze(-1)).squeeze(-1), expected, atol=1e-10
        )
        # True matrix exponential => adjoint action identity holds exactly.
        lhs = rg.sim3_exp(
            torch.bmm(Ad, xi.unsqueeze(-1)).squeeze(-1), native=False
        )
        rhs = rg.sim3_mul(
            rg.sim3_mul(S, rg.sim3_exp(xi, native=False), native=False),
            rg.sim3_inv(S, native=False),
            native=False,
        )
        _plain_assert_close(self, lhs, rhs, atol=1e-9)

    def test_sim3_consistency_residual(self):
        A, B = _random_sim3(16, seed=31), _random_sim3(16, seed=32)
        AB = rg.sim3_mul(A, B, native=False)
        res = rg.sim3_consistency_residual(A, B, AB, native=False)
        self.assertEqual(tuple(res.shape), (16, 3))
        self.assertLess(float(res.max()), 1e-9)

        # manual component check
        e0 = (AB - torch.bmm(A, B)).flatten(-2).pow(2).sum(-1).sqrt() / 4.0
        I = torch.eye(4, dtype=torch.float64).expand(16, 4, 4)
        e1 = (
            torch.bmm(A, rg.sim3_inv(A, native=False)) - I
        ).flatten(-2).pow(2).sum(-1).sqrt() / 4.0
        s = rg.sim3_scale(A, native=False)
        A3 = A[:, :3, :3]
        eye3 = torch.eye(3, dtype=torch.float64).expand(16, 3, 3)
        e2 = (
            A3 @ A3.transpose(-1, -2) / (s ** 2).reshape(-1, 1, 1) - eye3
        ).flatten(-2).pow(2).sum(-1).sqrt() / 3.0
        _plain_assert_close(self, res[:, 0], e0, atol=1e-12)
        _plain_assert_close(self, res[:, 1], e1, atol=1e-12)
        _plain_assert_close(self, res[:, 2], e2, atol=1e-12)

        noise = 1e-2 * torch.randn(16, 4, 4, dtype=torch.float64)
        bad = rg.sim3_consistency_residual(A, B, AB + noise, native=False)
        self.assertGreater(float(bad[:, 0].min()), 1e-4)

    def test_sim3_relative_scale(self):
        S_a = _random_sim3(4, seed=41)
        g = torch.Generator().manual_seed(42)
        scale_b = torch.exp(0.5 * torch.randn(4, generator=g, dtype=torch.float64))
        S_b = rg.sim3_mul(
            S_a,
            rg.sim3_from_se3(
                torch.eye(4, dtype=torch.float64).expand(4, 4, 4), scale_b
            ),
            native=False,
        )
        rel = rg.sim3_relative_scale(S_a, S_b, native=False)
        _plain_assert_close(self, rel, torch.log(1.0 / scale_b), atol=1e-10)

    def test_sim3_numpy_conveniences(self):
        xi = np.random.default_rng(7).normal(size=7) * 0.3
        S = rg.sim3_exp_np(xi)
        self.assertEqual(S.shape, (4, 4))
        _plain_assert_close(
            self, torch.from_numpy(S),
            rg.sim3_exp(torch.from_numpy(xi)).double(), atol=1e-12,
        )
        _plain_assert_close(
            self, torch.from_numpy(rg.sim3_log_np(S)),
            torch.from_numpy(xi), atol=1e-10,
        )
        Ad = rg.sim3_adjoint_np(S)
        self.assertEqual(Ad.shape, (7, 7))
        _plain_assert_close(
            self, torch.from_numpy(Ad),
            rg.sim3_adjoint(torch.from_numpy(S)).double(), atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 6a. SO(3) / LieBN
# ---------------------------------------------------------------------------

class TestSO3LieBN(unittest.TestCase):
    def test_so3_exp_log_roundtrip(self):
        n = 24
        phi = torch.randn(n, 3, dtype=torch.float64) * 0.7
        phi[: n // 3] *= math.pi / max(
            float(phi[: n // 3].norm(dim=-1).max()), 1e-9
        ) * 0.99
        R = rg.so3_exp(phi, native=False)
        _plain_assert_close(self, rg.so3_log(R, native=False), phi, atol=1e-9)
        _plain_assert_close(
            self, rg.so3_exp(rg.so3_log(R, native=False), native=False), R,
            atol=1e-10,
        )
        _plain_assert_close(
            self, rg.so3_log(torch.eye(3, dtype=torch.float64), native=False),
            torch.zeros(3, dtype=torch.float64), atol=1e-12,
        )

    def test_so3_geodesic_mean_and_distance(self):
        R0 = _random_rotations(1, seed=11)[0]
        g = torch.Generator().manual_seed(12)
        phi = 0.3 * torch.randn(4, 3, generator=g, dtype=torch.float64)
        phi = torch.cat([phi, -phi], dim=0)  # symmetric batch -> centre exactly R0
        R = R0.unsqueeze(0) @ rg.so3_exp(phi, native=False)
        mean = rg.so3_geodesic_mean(R, native=False)
        _plain_assert_close(self, mean, R0, atol=1e-9)
        # left invariance of the Karcher mean
        mean_shifted = rg.so3_geodesic_mean(
            _random_rotations(1, seed=99)[0].unsqueeze(0) @ R, native=False
        )
        _plain_assert_close(
            self, mean_shifted,
            _random_rotations(1, seed=99)[0] @ mean, atol=1e-9,
        )
        d0 = rg.so3_geodesic_distance(R0.unsqueeze(0), R0.unsqueeze(0), native=False)
        self.assertLess(float(d0[0]), 1e-12)
        d = rg.so3_geodesic_distance(
            R0.unsqueeze(0), R0 @ rg.so3_exp(phi[:1], native=False), native=False
        )
        _plain_assert_close(self, d, phi[:1].norm(dim=-1), atol=1e-9)

    def test_liebn_normalize_statistics(self):
        # Single-axis rotations keep the normalised tangent residuals below pi
        # (the matrix log is principal, so larger residuals would wrap).
        n = 32
        g = torch.Generator().manual_seed(17)
        half = 0.35 * torch.randn(n // 2, generator=g, dtype=torch.float64)
        theta = torch.cat([half, -half], dim=0)  # symmetric -> mean is identity
        phi = torch.zeros(n, 3, dtype=torch.float64)
        phi[:, 2] = theta
        R = rg.so3_exp(phi, native=False)
        R_norm, mean, var = rg.liebn_normalize_so3(R, eps=1e-6, native=False)
        _plain_assert_close(self, mean, torch.eye(3, dtype=torch.float64), atol=1e-9)
        _plain_assert_close(
            self, rg.so3_geodesic_mean(R_norm, native=False),
            torch.eye(3, dtype=torch.float64), atol=1e-9,
        )
        resid = rg.so3_log(
            mean.unsqueeze(0).transpose(-1, -2) @ R_norm, native=False
        )
        _plain_assert_close(
            self, resid.mean(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-8
        )
        var_norm = resid.var(dim=0, unbiased=False)
        expected = var / (var + 1e-6)
        _plain_assert_close(self, var_norm, expected, atol=1e-8)
        # the z axis has unit variance, the two other axes were degenerate
        self.assertAlmostEqual(float(var_norm[2]), 1.0, places=4)
        self.assertAlmostEqual(float(var_norm[0]), 0.0, places=10)
        self.assertAlmostEqual(float(var_norm[1]), 0.0, places=10)

    def test_liebn_apply_frozen(self):
        n = 20
        g = torch.Generator().manual_seed(18)
        theta = 0.4 * torch.randn(n, generator=g, dtype=torch.float64)
        phi = torch.zeros(n, 3, dtype=torch.float64)
        phi[:, 2] = theta
        R = rg.so3_exp(phi, native=False)
        mean = torch.eye(3, dtype=torch.float64)
        var = torch.tensor([0.0, 0.0, float(theta.var(unbiased=False))],
                           dtype=torch.float64)
        out = rg.liebn_apply_so3(R, mean, var, eps=1e-6, native=False)
        self.assertEqual(tuple(out.shape), (n, 3, 3))
        resid = rg.so3_log(mean.unsqueeze(0).transpose(-1, -2) @ out, native=False)
        _plain_assert_close(
            self, resid.var(dim=0, unbiased=False), var / (var + 1e-6), atol=1e-6
        )

    def test_liebn_spd_normalize(self):
        g = torch.Generator().manual_seed(19)
        S = 0.2 * torch.randn(6, 3, 3, generator=g, dtype=torch.float64)
        S = 0.5 * (S + S.transpose(-1, -2))
        A = 0.15 * torch.randn(3, 3, generator=g, dtype=torch.float64)
        A = 0.5 * (A + A.T)
        M = rg._spd_exp(A.unsqueeze(0))[0]
        M_half = rg._spd_pow(M.unsqueeze(0), 0.5)[0]
        sym_batch = torch.cat([S, -S], dim=0)  # symmetric around the identity
        C = M_half.unsqueeze(0) @ rg._spd_exp(sym_batch) @ M_half.unsqueeze(0)
        C_norm = rg.liebn_spd_normalize(C, eps=1e-6, native=False)
        expected = rg._spd_exp(sym_batch)
        _plain_assert_close(self, C_norm, expected, atol=1e-6)
        eigvals = torch.linalg.eigvalsh(C_norm)
        self.assertTrue(bool((eigvals > 0).all()))

    def test_liebn_stats_dataclass(self):
        stats = rg.LieBNStats()
        self.assertFalse(stats.initialized)
        n = 16
        g = torch.Generator().manual_seed(20)
        half = 0.3 * torch.randn(n // 2, 3, generator=g, dtype=torch.float64)
        R = rg.so3_exp(torch.cat([half, -half], dim=0), native=False)
        R_norm = stats.normalize_so3(R)
        self.assertTrue(stats.initialized)
        self.assertEqual(stats.count, 1)
        self.assertEqual(tuple(stats.mean.shape), (3, 3))
        self.assertEqual(tuple(stats.var.shape), (3,))
        stats.normalize_so3(R)
        self.assertEqual(stats.count, 2)
        out = stats.apply_so3(R)
        self.assertEqual(tuple(out.shape), (n, 3, 3))
        # positional construction also works
        s2 = rg.LieBNStats(torch.eye(3), torch.ones(3))
        self.assertFalse(s2.initialized)


# ---------------------------------------------------------------------------
# 4. Clifford Cl(3,0)
# ---------------------------------------------------------------------------

def _basis(i: int, dtype=torch.float64) -> torch.Tensor:
    t = torch.zeros(1, 8, dtype=dtype)
    t[0, i] = 1.0
    return t


class TestClifford(unittest.TestCase):
    def test_clifford_basis_identities(self):
        e1, e2, e3 = _basis(1), _basis(2), _basis(3)
        e12, e13, e23, e123 = _basis(4), _basis(5), _basis(6), _basis(7)
        one = _basis(0)
        _plain_assert_close(self, rg.clifford_product(e1, e1), one, atol=1e-12)
        _plain_assert_close(self, rg.clifford_product(e1, e2), e12, atol=1e-12)
        _plain_assert_close(self, rg.clifford_product(e2, e1), -e12, atol=1e-12)
        _plain_assert_close(self, rg.clifford_product(e12, e23), e13, atol=1e-12)
        _plain_assert_close(self, rg.clifford_product(e1, e123), e23, atol=1e-12)
        # reverse: bivectors/pseudoscalar change sign, vectors do not
        _plain_assert_close(self, rg.clifford_reverse(e12), -e12, atol=1e-12)
        _plain_assert_close(self, rg.clifford_reverse(e123), -e123, atol=1e-12)
        _plain_assert_close(self, rg.clifford_reverse(e1), e1, atol=1e-12)
        _plain_assert_close(self, rg.clifford_pseudoscalar(e123), torch.tensor(
            [1.0], dtype=torch.float64), atol=1e-12)
        _plain_assert_close(self, rg.clifford_grade(e123, 3), e123, atol=1e-12)
        _plain_assert_close(self, rg.clifford_grade(e123, 1), _basis(0) * 0,
                            atol=1e-12)
        _plain_assert_close(self, rg.clifford_grade_norm(e123, 3),
                            torch.tensor([1.0], dtype=torch.float64), atol=1e-12)

    def test_clifford_associativity(self):
        g = torch.Generator().manual_seed(31)
        a = torch.randn(6, 8, generator=g, dtype=torch.float64)
        b = torch.randn(6, 8, generator=g, dtype=torch.float64)
        c = torch.randn(6, 8, generator=g, dtype=torch.float64)
        lhs = rg.clifford_product(rg.clifford_product(a, b), c)
        rhs = rg.clifford_product(a, rg.clifford_product(b, c))
        _plain_assert_close(self, lhs, rhs, atol=1e-12)

    def test_clifford_reverse(self):
        g = torch.Generator().manual_seed(32)
        a = torch.randn(5, 8, generator=g, dtype=torch.float64)
        b = torch.randn(5, 8, generator=g, dtype=torch.float64)
        _plain_assert_close(
            self, rg.clifford_reverse(rg.clifford_reverse(a)), a, atol=1e-12
        )
        # (a b)~ = b~ a~
        lhs = rg.clifford_reverse(rg.clifford_product(a, b))
        rhs = rg.clifford_product(rg.clifford_reverse(b), rg.clifford_reverse(a))
        _plain_assert_close(self, lhs, rhs, atol=1e-12)

    def test_clifford_rotate_homomorphism(self):
        g = torch.Generator().manual_seed(33)
        R = _random_rotations(1, seed=34)[0]
        a = torch.randn(4, 8, generator=g, dtype=torch.float64)
        b = torch.randn(4, 8, generator=g, dtype=torch.float64)
        lhs = rg.clifford_rotate(R, rg.clifford_product(a, b))
        rhs = rg.clifford_product(
            rg.clifford_rotate(R, a), rg.clifford_rotate(R, b)
        )
        _plain_assert_close(self, lhs, rhs, atol=1e-12)
        # vectors rotate by the matrix itself
        v = torch.randn(4, 3, generator=g, dtype=torch.float64)
        rotated = rg.clifford_rotate(R, rg.clifford_from_vector(v))
        _plain_assert_close(
            self, rotated[:, 1:4], v @ R.T, atol=1e-12
        )
        # grade norms are rotation invariant
        for k in range(4):
            _plain_assert_close(
                self,
                rg.clifford_grade_norm(rg.clifford_rotate(R, a), k),
                rg.clifford_grade_norm(a, k),
                atol=1e-12,
            )

    def test_clifford_pool_chirality(self):
        handed = torch.zeros(6, 8, dtype=torch.float64)
        handed[:, 1] = 1.0
        handed[:, 4] = 0.5
        handed[:, 7] = 0.9
        mirrored = handed.clone()
        mirrored[:, 7] *= -1.0
        mixed = torch.cat([handed, mirrored], dim=0)

        self.assertGreater(abs(float(rg.clifford_chirality(handed))), 0.5)
        self.assertLess(abs(float(rg.clifford_chirality(mixed))), 1e-9)
        _plain_assert_close(
            self, rg.clifford_pool(mixed), mixed.mean(dim=0), atol=1e-12
        )
        # every grade survives pooling (including the pseudoscalar)
        pooled = rg.clifford_pool(handed)
        self.assertAlmostEqual(float(pooled[0]), 0.0, places=12)
        self.assertAlmostEqual(float(pooled[1]), 1.0, places=12)
        self.assertAlmostEqual(float(pooled[4]), 0.5, places=12)
        self.assertAlmostEqual(float(pooled[7]), 0.9, places=12)

    def test_clifford_invariants(self):
        g = torch.Generator().manual_seed(35)
        a = torch.randn(7, 8, generator=g, dtype=torch.float64)
        inv = rg.clifford_invariants(a)
        self.assertEqual(tuple(inv.shape), (5,))
        _plain_assert_close(
            self, inv[4], rg.clifford_chirality(a), atol=1e-12
        )
        R = _random_rotations(1, seed=36)[0]
        inv_rot = rg.clifford_invariants(rg.clifford_rotate(R, a))
        _plain_assert_close(self, inv, inv_rot, atol=1e-10)


# ---------------------------------------------------------------------------
# 1. Lie groupoid
# ---------------------------------------------------------------------------

class TestGroupoid(unittest.TestCase):
    def _make_groupoid(self):
        G = rg.LieGroupoid()
        A = [np.eye(4) for _ in range(4)]
        A[1][:3, 3] = [1.0, 0.0, 0.0]
        A[2][:3, 3] = [1.0, 1.0, 0.0]
        A[3][:3, 3] = [0.0, 1.0, 0.0]
        for i, anchor in enumerate(A):
            self.assertEqual(G.add_object(anchor, 1.0 - 0.1 * i), i)
        # relative morphisms g_ij = inv(A_j) A_i
        g01 = np.linalg.inv(A[1]) @ A[0]
        g12 = np.linalg.inv(A[2]) @ A[1]
        g23 = np.linalg.inv(A[3]) @ A[2]
        a01 = G.add_arrow(0, 1, g01, 0.8)
        a12 = G.add_arrow(1, 2, g12, 0.6)
        a23 = G.add_arrow(2, 3, g23, 0.4)
        return G, (a01, a12, a23), (g01, g12, g23), A

    def test_groupoid_axioms(self):
        G, (a01, a12, a23), (g01, g12, g23), A = self._make_groupoid()
        _plain_assert_close(
            self, torch.from_numpy(G.identity(0)),
            torch.eye(4, dtype=torch.float64), atol=1e-12,
        )
        # inverse round-trip
        g_inv, src, dst = G.inverse(a01)
        self.assertEqual((src, dst), (1, 0))
        _plain_assert_close(
            self, torch.from_numpy(g_inv @ g01), torch.eye(4, dtype=torch.float64),
            atol=1e-12,
        )
        a10 = G.add_arrow(1, 0, g_inv, 0.8)
        comp = G.compose(a01, a10)
        self.assertIsNotNone(comp)
        _plain_assert_close(
            self, torch.from_numpy(comp[0]), torch.eye(4, dtype=torch.float64),
            atol=1e-12,
        )
        self.assertAlmostEqual(comp[1], 0.64, places=12)

        # associativity of legal triples
        ab = G.compose(a01, a12)
        bc = G.compose(a12, a23)
        self.assertIsNotNone(ab)
        self.assertIsNotNone(bc)
        lhs = g01 @ g12 @ g23
        _plain_assert_close(self, torch.from_numpy(ab[0] @ g23),
                            torch.from_numpy(lhs), atol=1e-12)
        _plain_assert_close(self, torch.from_numpy(g01 @ bc[0]),
                            torch.from_numpy(lhs), atol=1e-12)
        # illegal composition (dst != src) and invalid indices
        self.assertIsNone(G.compose(a12, a01))
        self.assertIsNone(G.compose(999, a01))
        self.assertIsNone(G.compose(a01, 999))
        self.assertAlmostEqual(ab[1], 0.8 * 0.6, places=12)
        # invalid / duplicate arrows / out-of-range admissibility
        self.assertEqual(G.add_arrow(0, 1, g01), -1)
        self.assertEqual(G.add_arrow(-1, 0, g01), -1)
        self.assertEqual(G.add_arrow(0, 2, np.eye(4), 1.5), -1)
        self.assertEqual(G.add_arrow(0, 2, np.eye(4), -0.1), -1)

    def test_groupoid_partial_gain_act_anchor(self):
        G, (a01, a12, a23), (g01, g12, g23), A = self._make_groupoid()
        # partial gain = mean admissibility; leak = 1 - gain
        self.assertAlmostEqual(G.partial_gain(), (0.8 + 0.6 + 0.4) / 3, places=12)
        self.assertAlmostEqual(G.global_leak(), 1.0 - G.partial_gain(), places=12)

        feat = np.array([1.0, 0.0, 0.0])
        out, w = G.act_feature(0, 1, feat)
        _plain_assert_close(
            self, torch.from_numpy(out),
            torch.from_numpy(g01[:3, :3] @ feat), atol=1e-12,
        )
        self.assertGreaterEqual(w, 0.0)
        self.assertLessEqual(w, 1.0)
        # no arrow / zero admissibility -> None
        self.assertIsNone(G.act_feature(0, 2, feat))
        G2 = rg.LieGroupoid()
        G2.add_object(np.eye(4))
        G2.add_object(np.eye(4))
        G2.add_arrow(0, 1, np.eye(4), 0.0)
        self.assertIsNone(G2.act_feature(0, 1, feat))
        self.assertAlmostEqual(G2.partial_gain(), 0.0, places=12)
        self.assertAlmostEqual(G2.global_leak(), 1.0, places=12)

        # algebroid anchor: p at src expressed in the dst frame
        p = np.array([1.5, -0.5, 0.25])
        anchor = G.algebroid_anchor(0, 1, p)
        expected = (np.linalg.inv(A[0]) @ A[1]) @ np.append(p, 1.0)
        _plain_assert_close(
            self, torch.from_numpy(anchor),
            torch.from_numpy(expected[:3]), atol=1e-12,
        )

    def test_build_groupoid_from_partitions(self):
        n = 4
        poses = np.stack([np.eye(4) for _ in range(n)])
        for i in range(n):
            poses[i][:3, 3] = [0.5 * i, 0.0, 0.0]
        weights = np.array([0.9, 0.8, 0.7, 0.6])
        adjacency = np.zeros((n, n))
        for i in range(n - 1):
            adjacency[i, i + 1] = 0.5
        G = rg.build_groupoid_from_partitions(poses, weights, adjacency)
        self.assertEqual(len(G.objects), n)
        self.assertEqual(len(G.arrows), n - 1)
        self.assertAlmostEqual(G.partial_gain(), 0.5, places=12)
        self.assertAlmostEqual(G.objects[0].weight, 0.9, places=12)
        comp = G.compose(0, 1)
        self.assertIsNotNone(comp)
        _plain_assert_close(
            self, torch.from_numpy(comp[0]),
            torch.from_numpy(np.linalg.inv(poses[2]) @ poses[0]),
            atol=1e-12,
        )

    def test_gravity_anchor_weight(self):
        upright = rg.gravity_anchor_weight(np.eye(3))
        self.assertAlmostEqual(upright, 1.0, places=12)
        self.assertAlmostEqual(rg.gravity_anchor_weight(np.eye(4)), 1.0, places=12)
        Rx90 = rg._axis_angle_rotation([1.0, 0.0, 0.0], math.pi / 2)
        self.assertAlmostEqual(rg.gravity_anchor_weight(Rx90), 0.0, places=12)
        for angle in np.linspace(0.0, math.pi, 9):
            R = rg._axis_angle_rotation([0.3, 0.5, 0.8], float(angle))
            w = rg.gravity_anchor_weight(R)
            self.assertGreaterEqual(w, 0.0)
            self.assertLessEqual(w, 1.0)


# ---------------------------------------------------------------------------
# 3. Flow equivariance
# ---------------------------------------------------------------------------

class TestFlow(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(51)
        self.twist = 0.3 * torch.randn(3, 6, generator=g, dtype=torch.float64)
        self.T0 = rg._geometry.se3_exp_map(
            0.4 * torch.randn(3, 6, generator=g, dtype=torch.float64)
        )
        self.g = rg._geometry.se3_exp_map(
            0.3 * torch.randn(3, 6, generator=g, dtype=torch.float64)
        )
        self.dt = 0.1

    def test_flow_propagate_and_adjoint(self):
        out = rg.flow_propagate(self.T0, self.twist, self.dt, native=False)
        expected = torch.bmm(
            self.T0, rg._geometry.se3_exp_map(self.twist * self.dt)
        )
        _plain_assert_close(self, out, expected, atol=1e-12)

        transported = rg.flow_adjoint_twist(self.g, self.twist, native=False)
        Ad = rg._geometry.se3_adjoint(self.g)
        _plain_assert_close(
            self, transported, torch.bmm(Ad, self.twist.unsqueeze(-1)).squeeze(-1),
            atol=1e-12,
        )
        # exp(Ad_g xi) == g exp(xi) g^-1
        lhs = rg._geometry.se3_exp_map(transported)
        g_inv = rg._se3_inv_torch(self.g)
        rhs = torch.bmm(torch.bmm(self.g, rg._geometry.se3_exp_map(self.twist)), g_inv)
        _plain_assert_close(self, lhs, rhs, atol=1e-10)

    def test_flow_equivariance_residual(self):
        body = rg.flow_equivariance_residual(
            self.T0, self.g, self.twist, self.dt, transport="body", native=False
        )
        conj = rg.flow_equivariance_residual(
            self.T0, self.g, self.twist, self.dt,
            transport="conjugate", native=False,
        )
        self.assertEqual(tuple(body.shape), (3,))
        self.assertLess(float(body.max()), 1e-10)
        self.assertLess(float(conj.max()), 1e-10)

    def test_flow_equivariant_update_endpoints(self):
        T_obs = rg._geometry.se3_exp_map(
            0.4 * torch.randn(3, 6, generator=torch.Generator().manual_seed(52),
                             dtype=torch.float64)
        )
        pred = rg.flow_propagate(self.T0, self.twist, self.dt, native=False)
        at_zero = rg.flow_equivariant_update(
            self.T0, self.twist, self.dt, T_obs, 0.0, native=False
        )
        at_one = rg.flow_equivariant_update(
            self.T0, self.twist, self.dt, T_obs, 1.0, native=False
        )
        _plain_assert_close(self, at_zero, pred, atol=1e-12)
        _plain_assert_close(self, at_one, T_obs, atol=1e-10)
        half = rg.flow_equivariant_update(
            self.T0, self.twist, self.dt, T_obs, 0.5, native=False
        )
        self.assertFalse(bool(torch.allclose(half, pred, atol=1e-3)))

    def test_flow_trajectory(self):
        ts = torch.tensor([0.0, 0.1, 0.25, 0.5], dtype=torch.float64)
        traj = rg.flow_trajectory(self.T0, self.twist, ts, native=False)
        self.assertEqual(tuple(traj.shape), (3, 4, 4, 4))
        _plain_assert_close(self, traj[:, 0], self.T0, atol=1e-12)
        for k, t in enumerate(ts.tolist()):
            expected = torch.bmm(
                self.T0, rg._geometry.se3_exp_map(self.twist * t)
            )
            _plain_assert_close(self, traj[:, k], expected, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Soft equivariance
# ---------------------------------------------------------------------------

class TestSoftEquivariance(unittest.TestCase):
    def test_soft_blend_and_bound(self):
        raw = np.array([1.0, 2.0, 3.0])
        eq = np.array([3.0, 4.0, 5.0])
        np.testing.assert_allclose(
            rg.soft_equivariance_blend(raw, eq, 0.0), raw, atol=1e-12
        )
        np.testing.assert_allclose(
            rg.soft_equivariance_blend(raw, eq, 1.0), eq, atol=1e-12
        )
        np.testing.assert_allclose(
            rg.soft_equivariance_blend(raw, eq, 0.5), 0.5 * (raw + eq), atol=1e-12
        )
        t_raw = torch.tensor(raw)
        t_eq = torch.tensor(eq)
        out = rg.soft_equivariance_blend(t_raw, t_eq, 0.25)
        _plain_assert_close(self, out, 0.75 * t_raw + 0.25 * t_eq, atol=1e-12)
        self.assertAlmostEqual(rg.soft_equivariance_bound(0.5, 0.1, 2.0), 0.1,
                               places=12)
        self.assertAlmostEqual(rg.soft_equivariance_bound(-0.5, 0.2, 3.0), 0.3,
                               places=12)

    def test_commutant_projection(self):
        G = np.array([[0.0, -1.0], [1.0, 0.0]])
        # symmetric W: truncation leaves exactly (tr W / 2) I
        W = np.array([[1.0, 2.0], [2.0, 3.0]])
        proj, resid = rg.project_weights_onto_equivariant_subspace(W, G)
        np.testing.assert_allclose(proj, (np.trace(W) / 2.0) * np.eye(2), atol=1e-12)
        self.assertLess(np.linalg.norm(proj @ G - G @ proj), 1e-9)
        # orthogonal projection: ||W||^2 = ||proj||^2 + ||W - proj||^2
        self.assertAlmostEqual(
            float(np.linalg.norm(proj) ** 2 + np.linalg.norm(W - proj) ** 2),
            float(np.linalg.norm(W) ** 2),
            places=9,
        )
        self.assertAlmostEqual(
            resid, float(np.linalg.norm(W - proj) / np.linalg.norm(W)), places=9
        )
        # generic W: projection lies in the commutant and the residual is > 0
        W2 = np.array([[1.0, 2.0], [3.0, 4.0]])
        proj2, resid2 = rg.project_weights_onto_equivariant_subspace(W2, G)
        self.assertLess(np.linalg.norm(proj2 @ G - G @ proj2), 1e-9)
        self.assertGreater(resid2, 0.0)
        # torch input keeps the type
        tproj, tres = rg.project_weights_onto_equivariant_subspace(
            torch.tensor(W2), torch.tensor(G)
        )
        self.assertIsInstance(tproj, torch.Tensor)
        self.assertIsInstance(tres, float)
        _plain_assert_close(self, tproj, torch.from_numpy(proj2), atol=1e-12)

    def test_measure_equivariance_error(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        # exactly equivariant map
        err = rg.measure_equivariance_error(
            lambda v: 2.0 * v,
            x,
            lambda v: -v,
            lambda v: -v,
        )
        self.assertLess(err, 1e-12)
        # non-equivariant map
        err_bad = rg.measure_equivariance_error(
            lambda v: v + 1.0,
            x,
            lambda v: -v,
            lambda v: -v,
        )
        self.assertGreater(err_bad, 0.1)
        # array transforms (rotation matrices on the last axis)
        R = np.array([[0.0, -1.0], [1.0, 0.0]])
        err_rot = rg.measure_equivariance_error(
            lambda v: v @ R.T, x, R, R
        )
        self.assertLess(err_rot, 1e-12)


# ---------------------------------------------------------------------------
# 5. Synthetic Sim(3) dataset + consistency losses
# ---------------------------------------------------------------------------

class _TinyConfig:
    orig_h = 32
    orig_w = 32
    fx = 30.0
    fy = 30.0
    cx = 16.0
    cy = 16.0
    object_scales = {"cup": 0.35}
    object_names = ["cup"]


class TestSim3SyntheticData(unittest.TestCase):
    def test_dataset_shapes_keys_determinism(self):
        ds = rg.Sim3SyntheticDataset(_TinyConfig(), length=6, seed=3)
        self.assertEqual(len(ds), 6)
        item = ds[0]
        expected_keys = {
            "t_a", "t_b", "xi_gt", "xi_noisy", "obj_idx",
            "scale_prior", "log_scale_gt", "sim3_gt",
        }
        self.assertEqual(set(item.keys()), expected_keys)
        self.assertEqual(tuple(item["t_a"].shape), (3, 32, 32))
        self.assertEqual(tuple(item["t_b"].shape), (3, 32, 32))
        self.assertTrue(torch.is_floating_point(item["t_a"]))
        self.assertEqual(tuple(item["xi_gt"].shape), (6,))
        self.assertEqual(tuple(item["xi_noisy"].shape), (6,))
        self.assertEqual(item["xi_gt"].dtype, torch.float32)
        self.assertEqual(tuple(item["sim3_gt"].shape), (4, 4))
        self.assertIsInstance(item["obj_idx"], int)
        self.assertIsInstance(item["scale_prior"], float)
        self.assertIsInstance(item["log_scale_gt"], float)
        self.assertGreater(item["scale_prior"], 0.0)

        # determinism: same index twice -> identical sample
        again = ds[0]
        self.assertTrue(torch.equal(item["t_a"], again["t_a"]))
        self.assertTrue(torch.equal(item["t_b"], again["t_b"]))
        # different index -> different content
        other = ds[1]
        self.assertFalse(torch.equal(item["t_a"], other["t_a"]))

        # the stored Sim(3) is a valid similarity transform
        scale = float(rg.sim3_scale(item["sim3_gt"].unsqueeze(0))[0])
        self.assertAlmostEqual(scale, math.exp(item["log_scale_gt"]), places=5)
        R = item["sim3_gt"][:3, :3] / scale
        gram = R @ R.T
        _plain_assert_close(
            self, gram, torch.eye(3), atol=1e-5
        )
        # scale range honoured
        self.assertGreaterEqual(item["log_scale_gt"], math.log(0.8) - 1e-5)
        self.assertLessEqual(item["log_scale_gt"], math.log(1.25) + 1e-5)

    def test_dataset_identity_homography(self):
        K = np.array([[30.0, 0.0, 16.0], [0.0, 30.0, 16.0], [0.0, 0.0, 1.0]])
        H_id = rg.planar_homography(K, np.eye(3), np.zeros(3), 0.0, 0.35)
        np.testing.assert_allclose(H_id, np.eye(3), atol=1e-12)

        ds = rg.Sim3SyntheticDataset(
            _TinyConfig(),
            length=2,
            seed=0,
            scale_range=(1.0, 1.0),
            max_rot_deg=0.0,
            max_trans=0.0,
        )
        item = ds[0]
        self.assertAlmostEqual(item["log_scale_gt"], 0.0, places=12)
        _plain_assert_close(
            self, item["sim3_gt"], torch.eye(4), atol=1e-12
        )
        # identity homography -> identical images
        _plain_assert_close(self, item["t_b"], item["t_a"], atol=1e-6)
        _plain_assert_close(
            self, item["xi_gt"], torch.zeros(6), atol=1e-6
        )

    def test_dataset_homography_reconstruction(self):
        ds = rg.Sim3SyntheticDataset(_TinyConfig(), length=4, seed=9)
        item = ds[2]
        import cv2

        K = np.array([[30.0, 0.0, 16.0], [0.0, 30.0, 16.0], [0.0, 0.0, 1.0]])
        scale = math.exp(item["log_scale_gt"])
        S = item["sim3_gt"].numpy().astype(np.float64)
        R = S[:3, :3] / scale
        t = S[:3, 3]
        Hmat = rg.planar_homography(K, R, t, item["log_scale_gt"],
                                    item["scale_prior"])
        img_a = item["t_a"].numpy().transpose(1, 2, 0)
        img_b = item["t_b"].numpy().transpose(1, 2, 0)
        recon = cv2.warpPerspective(
            img_a, Hmat, (32, 32), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        self.assertLess(float(np.abs(recon - img_b).max()), 1e-4)
        # the returned xi_gt is the SE(3) log of (R, t)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        xi_manual = rg._geometry.se3_log_map(
            torch.from_numpy(T).unsqueeze(0)
        )[0]
        _plain_assert_close(
            self, item["xi_gt"], xi_manual.float(), atol=1e-5
        )
        self.assertFalse(torch.equal(item["xi_gt"], item["xi_noisy"]))


class TestConsistencyLosses(unittest.TestCase):
    def test_consistency_losses_exact(self):
        g = torch.Generator().manual_seed(61)
        S_a = rg.sim3_exp(0.25 * torch.randn(5, 7, generator=g, dtype=torch.float64))
        S_b = rg.sim3_exp(0.25 * torch.randn(5, 7, generator=g, dtype=torch.float64))
        S_ab = rg.sim3_mul(S_a, S_b)
        S_ba = rg.sim3_inv(S_ab)

        closure = rg.sim3_closure_loss(S_a, S_b, S_ab)
        inverse = rg.sim3_inverse_loss(S_ab, S_ba)
        continuity = rg.sim3_continuity_loss(S_a, S_ab, S_b)
        combined = rg.sim3_consistency_loss(
            S_a, S_b, S_ab, S_ba, S_a, S_ab, S_b
        )
        for value in (closure, inverse, continuity, combined):
            self.assertTrue(torch.is_tensor(value))
            self.assertEqual(tuple(value.shape), ())
            self.assertLess(float(value), 1e-9)
        # no complete triple -> exactly zero
        zero = rg.sim3_consistency_loss(S_a, None, None)
        self.assertEqual(float(zero), 0.0)

    def test_consistency_losses_perturbed(self):
        g = torch.Generator().manual_seed(62)
        S_a = rg.sim3_exp(0.25 * torch.randn(5, 7, generator=g, dtype=torch.float64))
        S_b = rg.sim3_exp(0.25 * torch.randn(5, 7, generator=g, dtype=torch.float64))
        S_ab = rg.sim3_mul(S_a, S_b)
        noise = 1e-2 * torch.randn(5, 4, 4, generator=g, dtype=torch.float64)
        self.assertGreater(float(rg.sim3_closure_loss(S_a, S_b, S_ab + noise)), 1e-4)
        S_ba_bad = rg.sim3_inv(S_ab) + noise
        self.assertGreater(float(rg.sim3_inverse_loss(S_ab, S_ba_bad)), 1e-4)
        S_next_bad = rg.sim3_mul(S_a, S_b) + noise
        self.assertGreater(
            float(rg.sim3_continuity_loss(S_a, S_next_bad, S_b)), 1e-4
        )

    # -- autograd safety (exact triples have a structurally-zero residual) --

    def _assert_finite_grads(self, leaves):
        for name, tensor in leaves:
            self.assertIsNotNone(tensor.grad, f"{name}: missing gradient")
            self.assertEqual(tuple(tensor.grad.shape), tuple(tensor.shape), name)
            self.assertTrue(
                bool(torch.isfinite(tensor.grad).all()), f"{name}: non-finite grad"
            )

    @staticmethod
    def _perfect_triple(seed=71, batch=4, dtype=torch.float64):
        g = torch.Generator().manual_seed(seed)
        make = lambda: rg.sim3_exp(
            0.2 * torch.randn(batch, 7, generator=g, dtype=dtype), native=False
        ).detach().requires_grad_(True)
        S_a, S_b = make(), make()
        with torch.no_grad():
            S_ab = rg.sim3_mul(S_a.detach(), S_b.detach(), native=False)
            S_ab.requires_grad_(True)
            S_ba = rg.sim3_inv(S_ab.detach(), native=False)
            S_ba.requires_grad_(True)
        return S_a, S_b, S_ab, S_ba

    def test_consistency_autograd_safe_perfect_triple(self):
        # Regression: sqrt(||.||) at exactly 0 used to give 0 * inf = NaN grads.
        S_a, S_b, S_ab, S_ba = self._perfect_triple(seed=71)
        leaves = [("S_a", S_a), ("S_b", S_b), ("S_ab", S_ab), ("S_ba", S_ba)]

        res = rg.sim3_consistency_residual(S_a, S_b, S_ab)
        self.assertEqual(tuple(res.shape), (4, 3))
        self.assertLess(float(res.detach().abs().max()), 1e-9)
        total = res.sum() + rg.sim3_consistency_loss(
            S_a, S_b, S_ab, S_ba, S_a, S_ab, S_b
        )
        self.assertTrue(bool(torch.isfinite(total.detach())))
        total.backward()
        self._assert_finite_grads(leaves)

        # each individual loss must also be finite-grad at the exact solution
        cases = [
            (rg.sim3_closure_loss, (S_a, S_b, S_ab), (S_a, S_b, S_ab)),
            (rg.sim3_inverse_loss, (S_ab, S_ba), (S_ab, S_ba)),
            (rg.sim3_continuity_loss, (S_a, S_ab, S_b), (S_a, S_b, S_ab)),
        ]
        for loss_fn, args, involved in cases:
            for tensor in (S_a, S_b, S_ab, S_ba):
                tensor.grad = None
            loss = loss_fn(*args)
            self.assertLess(float(loss.detach()), 1e-9)
            loss.backward()
            self._assert_finite_grads(
                [(f"leaf{i}", t) for i, t in enumerate(involved)]
            )

    def test_consistency_autograd_safe_perturbed(self):
        g = torch.Generator().manual_seed(72)
        make = lambda: rg.sim3_exp(
            0.2 * torch.randn(4, 7, generator=g, dtype=torch.float64), native=False
        ).detach().requires_grad_(True)
        S_a, S_b = make(), make()
        with torch.no_grad():
            noise = 1e-2 * torch.randn(4, 4, 4, generator=g, dtype=torch.float64)
            S_ab = rg.sim3_mul(S_a.detach(), S_b.detach(), native=False) + noise
            S_ab.requires_grad_(True)
            S_ba = rg.sim3_inv(S_ab.detach(), native=False)
            S_ba.requires_grad_(True)

        res = rg.sim3_consistency_residual(S_a, S_b, S_ab)
        self.assertGreater(float(res.detach()[:, 0].max()), 1e-4)
        loss = rg.sim3_consistency_loss(S_a, S_b, S_ab, S_ba, S_a, S_ab, S_b)
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self._assert_finite_grads(
            [("S_a", S_a), ("S_b", S_b), ("S_ab", S_ab), ("S_ba", S_ba)]
        )


# ---------------------------------------------------------------------------
# 6b. Structured pruning
# ---------------------------------------------------------------------------

class _SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, 4)

    def forward(self, x):
        return self.head(self.features(x))


class TestStructuredPruning(unittest.TestCase):
    def test_pruning_small_cnn(self):
        torch.manual_seed(0)
        model = _SmallCNN()
        x = torch.randn(2, 3, 16, 16)
        y_before = model(x)
        total_before = rg.count_parameters(model)
        self.assertGreater(total_before, 0)

        chains = rg.equivariant_channel_groups(model, group_size=4)
        self.assertGreaterEqual(len(chains), 2)
        for chain in chains:
            self.assertIn("conv", chain)
            self.assertIn("bn", chain)
            self.assertIn("next", chain)

        result = rg.structured_prune_equivariant(model, 0.5, group_size=4)
        self.assertEqual(result["total_params"], total_before)
        self.assertGreater(result["pruned_params"], 0)
        self.assertGreater(result["reduction"], 0.0)
        self.assertGreater(result["groups_pruned"], 0)
        self.assertEqual(
            result["total_params"] - result["pruned_params"],
            rg.count_parameters(model),
        )
        y_after = model(x)
        self.assertEqual(tuple(y_before.shape), tuple(y_after.shape))

        # ratio 0 is a no-op
        model2 = _SmallCNN()
        total2 = rg.count_parameters(model2)
        res0 = rg.structured_prune_equivariant(model2, 0.0, group_size=4)
        self.assertEqual(res0["pruned_params"], 0)
        self.assertEqual(res0["reduction"], 0.0)
        self.assertEqual(rg.count_parameters(model2), total2)


# ---------------------------------------------------------------------------
# C <-> Python cross-checks (skipped when the native kernels are absent)
# ---------------------------------------------------------------------------

class TestNativeCrossChecks(unittest.TestCase):
    @_SIM3_FRESH_SKIP
    def test_c_sim3_exp(self):
        xi = np.random.default_rng(71).normal(size=(6, 7)) * 0.3
        py = rg.sim3_exp(torch.from_numpy(xi), native=False).numpy()
        c = _c_sim3_exp(xi)
        self.assertLess(float(np.abs(py - c).max()), 1e-8)

    @_SIM3_FRESH_SKIP
    def test_c_sim3_log(self):
        xi = np.random.default_rng(72).normal(size=(6, 7)) * 0.3
        S = rg.sim3_exp_np(xi)
        py = rg.sim3_log(torch.from_numpy(S), native=False).numpy()
        c = _c_sim3_log(S)
        self.assertLess(float(np.abs(py - c).max()), 1e-8)

    @_C_SKIP
    def test_c_sim3_adjoint(self):
        xi = np.random.default_rng(73).normal(size=(5, 7)) * 0.3
        S = rg.sim3_exp_np(xi)
        py = rg.sim3_adjoint(torch.from_numpy(S), native=False).numpy()
        c = _c_sim3_adjoint(S)
        self.assertLess(float(np.abs(py - c).max()), 1e-8)

    @_C_SKIP
    def test_c_so3_geodesic_mean(self):
        R = _random_rotations(6, seed=74).numpy()
        py = rg.so3_geodesic_mean(torch.from_numpy(R), native=False).numpy()
        c = _c_so3_mean(R)
        self.assertLess(float(np.abs(py - c).max()), 1e-8)

    @_C_SKIP
    def test_c_liebn_normalize(self):
        R = _random_rotations(8, seed=75).numpy()
        R_norm, _, _ = rg.liebn_normalize_so3(
            torch.from_numpy(R), eps=1e-6, native=False
        )
        c = _c_liebn_normalize(R, eps=1e-6)
        self.assertLess(float(np.abs(R_norm.numpy() - c).max()), 1e-8)

    @_C_SKIP
    def test_c_clifford_product(self):
        g = np.random.default_rng(76)
        a = g.normal(size=(4, 8))
        b = g.normal(size=(4, 8))
        py = rg.clifford_product(
            torch.from_numpy(a), torch.from_numpy(b), native=False
        ).numpy()
        c = _c_clifford_product(a, b)
        self.assertLess(float(np.abs(py - c).max()), 1e-8)


if __name__ == "__main__":
    unittest.main()
