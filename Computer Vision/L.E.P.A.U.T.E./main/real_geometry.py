"""L.E.P.A.U.T.E. — real-geometry math / utility layer.

This module is the Python mirror of ``core/include/realgeom.h``.  It contains
every real-geometry *math* primitive
(no ``nn.Module`` classes — those live in ``main/real_nets.py``):

* **Sim(3)** torch algebra (batch-first) + NumPy conveniences,
* **SO(3)** helpers and **LieBN** (manifold batch normalisation),
* **Clifford Cl(3,0)** batched multivector ops (graded, chirality aware),
* **Lie groupoid / algebroid** NumPy object model (mirrors the C API),
* **flow equivariance** on one-parameter subgroups (time),
* **tunable soft equivariance** with a truncated commutant projection,
* **Sim(3)-consistent synthetic data** (exact planar-homography pairs) and the
  Flow6D-style closure / inverse / continuity losses,
* **equivariance-aware structured pruning** utilities.

Native-first rule
-----------------
Every function that has a native counterpart first tries the matching
``liblepaute_core`` symbol through the ctypes bindings added to
``main/geometry.py`` and only falls back to the pure torch / NumPy
implementation when ``HAS_C_REALGEOM`` is ``False`` (or when the input requires
gradients).  ``HAS_C_REALGEOM`` reports whether the native kernels were found at
import time.

Conventions: Z-up, row-major homogeneous matrices,
Sim(3) tangent order ``[rho(3), phi(3), sigma]`` with ``s = exp(sigma)``,
SE(3) tangent order ``[rho(3), phi(3)]``, angles in radians, batch-first
torch tensors.  Clifford basis order ``[1, e1, e2, e3, e12, e13, e23, e123]``.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

import geometry as _geometry
from globals import mps_safe

# ---------------------------------------------------------------------------
# Native availability flags
# ---------------------------------------------------------------------------

HAS_C_REALGEOM: bool = bool(getattr(_geometry, "_HAS_REALGEOM", False))
HAS_C_SIM3_OPTIMIZATION: bool = bool(
    getattr(_geometry, "_HAS_SIM3_OPTIMIZATION", False)
)

_C_LIB = getattr(_geometry, "_c_lib", None) if HAS_C_REALGEOM else None

_EPS = 1e-12

#: double import guards; convenience aliases used by the tests / other modules.
__all__ = [
    # Sim(3)
    "sim3_exp", "sim3_log", "sim3_mul", "sim3_inv", "sim3_adjoint",
    "sim3_scale", "sim3_from_se3", "sim3_to_se3", "sim3_consistency_residual",
    "sim3_relative_scale",
    "sim3_exp_np", "sim3_log_np", "sim3_adjoint_np",
    # SO(3) / LieBN
    "so3_exp", "so3_log", "so3_geodesic_mean", "so3_geodesic_distance",
    "liebn_normalize_so3", "liebn_apply_so3", "liebn_spd_normalize",
    "LieBNStats",
    # Clifford
    "clifford_product", "clifford_reverse", "clifford_grade",
    "clifford_grade_norm", "clifford_pseudoscalar", "clifford_rotate",
    "clifford_from_vector", "clifford_from_scalar", "clifford_pool",
    "clifford_chirality", "clifford_invariants",
    # groupoid
    "LieGroupoid", "build_groupoid_from_partitions", "gravity_anchor_weight",
    # flow
    "flow_propagate", "flow_adjoint_twist", "flow_equivariance_residual",
    "flow_equivariant_update", "flow_trajectory",
    # soft equivariance
    "soft_equivariance_blend", "soft_equivariance_bound",
    "project_weights_onto_equivariant_subspace", "measure_equivariance_error",
    # synthetic Sim(3) data + losses
    "Sim3SyntheticDataset", "planar_homography",
    "sim3_closure_loss", "sim3_inverse_loss", "sim3_continuity_loss",
    "sim3_consistency_loss",
    # pruning
    "count_parameters", "equivariant_channel_groups",
    "structured_prune_equivariant",
    # flags / native helpers
    "HAS_C_REALGEOM", "HAS_C_SIM3_OPTIMIZATION",
]


# ===========================================================================
# Generic helpers
# ===========================================================================

def _as_tensor(x) -> torch.Tensor:
    """Convert ``x`` (tensor / array / sequence) to a floating torch tensor.

    Existing tensors keep their dtype/device; int tensors are promoted to
    float32 (angles / points are continuous quantities).
    """
    if torch.is_tensor(x):
        if not x.is_floating_point():
            return x.float()
        return x
    arr = np.asarray(x)
    if arr.dtype.kind not in "fc":
        arr = arr.astype(np.float64)
    return torch.as_tensor(arr)


def _from_np(arr: np.ndarray, ref) -> torch.Tensor:
    """Bring a NumPy result back to ``ref``'s dtype/device.

    ``np.ascontiguousarray`` promotes 0-d arrays to shape ``(1,)``, so the
    native scalar results are handled explicitly.
    """
    a = np.asarray(arr)
    if a.ndim == 0:
        t = torch.as_tensor(float(a))
    else:
        t = torch.from_numpy(np.ascontiguousarray(a))
    if torch.is_tensor(ref):
        return t.to(device=ref.device, dtype=ref.dtype)
    return t


def _np64(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def _can_native(native: Optional[bool], *tensors) -> bool:
    """Native-first switch: honour an explicit ``native=`` override."""
    if native is False:
        return False
    if not HAS_C_REALGEOM or _C_LIB is None:
        return False
    if native is True:
        pass
    for t in tensors:
        if torch.is_tensor(t) and t.requires_grad:
            return False
    return True


def _eye_like(ref: torch.Tensor, n: int) -> torch.Tensor:
    return torch.eye(n, dtype=ref.dtype, device=ref.device)


def _skew_batch(v: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrices (differentiable)."""
    zero = torch.zeros_like(v[..., 0])
    rows = [
        torch.stack([zero, -v[..., 2], v[..., 1]], dim=-1),
        torch.stack([v[..., 2], zero, -v[..., 0]], dim=-1),
        torch.stack([-v[..., 1], v[..., 0], zero], dim=-1),
    ]
    return torch.stack(rows, dim=-2)


def _build_homogeneous(rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """Assemble (...,4,4) from (...,3,3) rotation and (...,3) translation."""
    top = torch.cat([rot, trans.unsqueeze(-1)], dim=-1)
    bottom = torch.zeros(
        rot.shape[:-2] + (1, 4), dtype=rot.dtype, device=rot.device
    )
    bottom = bottom.clone()
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], dim=-2)


def _scale_from_matrix(A: torch.Tensor) -> torch.Tensor:
    """Sim(3) scale ``s = cbrt(det(A))`` (sign preserving)."""
    det = torch.linalg.det(A)
    abs_det = torch.abs(det)
    s = torch.sign(det) * torch.pow(torch.clamp(abs_det, min=0.0), 1.0 / 3.0)
    return torch.where(torch.abs(det) > 1e-300, s, torch.ones_like(s))


#: Squared-norm floor / matching shift used by :func:`_safe_fro_norm`.
_NORM_FLOOR = 1e-12
_NORM_FLOOR_SHIFT = 1e-6  # == sqrt(_NORM_FLOOR)


def _safe_fro_norm(t: torch.Tensor) -> torch.Tensor:
    """Frobenius norm over the last two dims with a NaN-safe gradient at zero.

    ``sqrt(sum x^2)`` has an infinite derivative at the origin, so the
    structurally-zero consistency terms (a perfect triple has residual exactly
    zero) would poison ``backward()`` with ``0 * inf = NaN`` parameter
    gradients.  Clamping the squared norm and subtracting the matching
    constant keeps the *value* at a perfect fit exactly 0 while making the
    backward pass finite (0) there; for real residuals the value is unchanged
    up to the 1e-6 floor.
    """
    sq = t.flatten(-2).pow(2).sum(dim=-1)
    return torch.sqrt(torch.clamp(sq, min=_NORM_FLOOR)) - _NORM_FLOOR_SHIFT


# ===========================================================================
# Native bridges (only touched when the C library exports the symbols)
# ===========================================================================

def _sim3_struct():
    return _geometry.LePauteSim3()


def _sim3_tangent_struct():
    return _geometry.LePauteSim3Tangent()


def _sim3_to_struct(S_np: np.ndarray):
    S = _geometry.LePauteSim3()
    flat = np.asarray(S_np, dtype=np.float64).ravel()
    for i in range(16):
        S.data[i] = float(flat[i])
    return S


def _struct_to_sim3(S) -> np.ndarray:
    return np.ctypeslib.as_array(S.data).reshape(4, 4).copy()


def _se3_to_struct(T_np: np.ndarray):
    T = _geometry.LePauteSe3()
    flat = np.asarray(T_np, dtype=np.float64).ravel()
    for i in range(16):
        T.data[i] = float(flat[i])
    return T


def _struct_to_se3(T) -> np.ndarray:
    return np.ctypeslib.as_array(T.data).reshape(4, 4).copy()


def _tangent6_ptr(v_np: np.ndarray):
    return np.ascontiguousarray(v_np, dtype=np.float64).ctypes.data_as(
        ctypes.POINTER(ctypes.c_double)
    )


def _native_sim3_exp(xi_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    B = xi_np.shape[0]
    out = np.empty((B, 4, 4), dtype=np.float64)
    tan = _geometry.LePauteSim3Tangent()
    S = _geometry.LePauteSim3()
    for i in range(B):
        for j in range(7):
            tan.data[j] = float(xi_np[i, j])
        lib.lepaute_sim3_exp(ctypes.byref(tan), ctypes.byref(S))
        out[i] = _struct_to_sim3(S)
    return out


def _native_sim3_log(S_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    B = S_np.shape[0]
    out = np.empty((B, 7), dtype=np.float64)
    tan = _geometry.LePauteSim3Tangent()
    S = _geometry.LePauteSim3()
    for i in range(B):
        S = _sim3_to_struct(S_np[i])
        lib.lepaute_sim3_log(ctypes.byref(S), ctypes.byref(tan))
        out[i] = np.ctypeslib.as_array(tan.data).copy()
    return out


def _native_sim3_mul(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = A_np.shape[0]
    out = np.empty((n, 4, 4), dtype=np.float64)
    Sa, Sb, So = (
        _geometry.LePauteSim3(),
        _geometry.LePauteSim3(),
        _geometry.LePauteSim3(),
    )
    for i in range(n):
        Sa = _sim3_to_struct(A_np[i])
        Sb = _sim3_to_struct(B_np[i])
        lib.lepaute_sim3_mul(ctypes.byref(Sa), ctypes.byref(Sb), ctypes.byref(So))
        out[i] = _struct_to_sim3(So)
    return out


def _native_sim3_inv(S_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = S_np.shape[0]
    out = np.empty((n, 4, 4), dtype=np.float64)
    Si, So = _geometry.LePauteSim3(), _geometry.LePauteSim3()
    for i in range(n):
        Si = _sim3_to_struct(S_np[i])
        lib.lepaute_sim3_inv(ctypes.byref(Si), ctypes.byref(So))
        out[i] = _struct_to_sim3(So)
    return out


def _native_sim3_adjoint(S_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = S_np.shape[0]
    out = np.empty((n, 7, 7), dtype=np.float64)
    Si = _geometry.LePauteSim3()
    Ad = (ctypes.c_double * 49)()
    for i in range(n):
        Si = _sim3_to_struct(S_np[i])
        lib.lepaute_sim3_adjoint(ctypes.byref(Si), Ad)
        out[i] = np.ctypeslib.as_array(Ad).reshape(7, 7).copy()
    return out


def _native_sim3_scale(S_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = S_np.shape[0]
    out = np.empty(n, dtype=np.float64)
    Si = _geometry.LePauteSim3()
    for i in range(n):
        Si = _sim3_to_struct(S_np[i])
        out[i] = lib.lepaute_sim3_scale(ctypes.byref(Si))
    return out


def _native_sim3_from_se3(T_np: np.ndarray, scale_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = T_np.shape[0]
    out = np.empty((n, 4, 4), dtype=np.float64)
    T = _geometry.LePauteSe3()
    S = _geometry.LePauteSim3()
    for i in range(n):
        T = _se3_to_struct(T_np[i])
        lib.lepaute_sim3_from_se3(
            ctypes.byref(T), float(scale_np[i]), ctypes.byref(S)
        )
        out[i] = _struct_to_sim3(S)
    return out


def _native_sim3_to_se3(S_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lib = _C_LIB
    n = S_np.shape[0]
    T_out = np.empty((n, 4, 4), dtype=np.float64)
    scale = np.empty(n, dtype=np.float64)
    S = _geometry.LePauteSim3()
    T = _geometry.LePauteSe3()
    sc = ctypes.c_double(0.0)
    for i in range(n):
        S = _sim3_to_struct(S_np[i])
        lib.lepaute_sim3_to_se3(ctypes.byref(S), ctypes.byref(T), ctypes.byref(sc))
        T_out[i] = _struct_to_se3(T)
        scale[i] = sc.value
    return T_out, scale


def _native_sim3_consistency(
    A_np: np.ndarray, B_np: np.ndarray, AB_np: np.ndarray
) -> np.ndarray:
    lib = _C_LIB
    n = A_np.shape[0]
    out = np.empty((n, 3), dtype=np.float64)
    buf = (ctypes.c_double * 3)()
    Sa, Sb, Sab = (
        _geometry.LePauteSim3(),
        _geometry.LePauteSim3(),
        _geometry.LePauteSim3(),
    )
    for i in range(n):
        Sa = _sim3_to_struct(A_np[i])
        Sb = _sim3_to_struct(B_np[i])
        Sab = _sim3_to_struct(AB_np[i])
        lib.lepaute_sim3_consistency_residual(
            ctypes.byref(Sa), ctypes.byref(Sb), ctypes.byref(Sab), buf
        )
        out[i] = np.ctypeslib.as_array(buf).copy()
    return out


def _native_sim3_relative_scale(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = A_np.shape[0]
    out = np.empty(n, dtype=np.float64)
    Sa, Sb = _geometry.LePauteSim3(), _geometry.LePauteSim3()
    for i in range(n):
        Sa = _sim3_to_struct(A_np[i])
        Sb = _sim3_to_struct(B_np[i])
        out[i] = lib.lepaute_sim3_relative_scale(ctypes.byref(Sa), ctypes.byref(Sb))
    return out


def _native_so3_exp(phi_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = phi_np.shape[0]
    out = np.empty((n, 3, 3), dtype=np.float64)
    for i in range(n):
        p = np.ascontiguousarray(phi_np[i], dtype=np.float64)
        R = np.empty((3, 3), dtype=np.float64)
        lib.lepaute_so3_exp_matrix(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            R.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        out[i] = R
    return out


def _native_so3_log(R_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = R_np.shape[0]
    out = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        r = np.ascontiguousarray(R_np[i], dtype=np.float64)
        p = np.empty(3, dtype=np.float64)
        lib.lepaute_so3_log_matrix(
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        out[i] = p
    return out


def _native_so3_mean(R_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = R_np.shape[0]
    if n == 0:
        return np.eye(3)
    batch = np.ascontiguousarray(R_np.reshape(-1), dtype=np.float64)
    out = np.empty((3, 3), dtype=np.float64)
    ret = lib.lepaute_so3_mean(
        batch.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if ret != 0:
        return np.eye(3)
    return out


def _native_so3_distance(R1_np: np.ndarray, R2_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = R1_np.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        a = np.ascontiguousarray(R1_np[i], dtype=np.float64)
        b = np.ascontiguousarray(R2_np[i], dtype=np.float64)
        out[i] = lib.lepaute_so3_geodesic_distance(
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    return out


def _native_liebn_normalize(R_np: np.ndarray, eps: float) -> np.ndarray:
    lib = _C_LIB
    n = R_np.shape[0]
    buf = np.ascontiguousarray(R_np.reshape(-1), dtype=np.float64)
    ret = lib.lepaute_liebn_so3_normalize(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n),
        float(eps),
        None,
    )
    if ret != 0:
        return R_np.copy()
    return buf.reshape(n, 3, 3)


def _native_liebn_apply(
    R_np: np.ndarray, mean_np: np.ndarray, var_np: np.ndarray, eps: float
) -> np.ndarray:
    lib = _C_LIB
    n = R_np.shape[0]
    state = _geometry.LePauteLieBnState()
    for i in range(9):
        state.mean[i] = float(np.asarray(mean_np, dtype=np.float64).ravel()[i])
    for i in range(3):
        state.var[i] = float(np.asarray(var_np, dtype=np.float64).ravel()[i])
    state.momentum = 0.0
    state.count = 1
    state.initialized = 1
    inp = np.ascontiguousarray(R_np.reshape(-1), dtype=np.float64)
    out = np.empty_like(inp)
    ret = lib.lepaute_liebn_so3_apply(
        inp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n),
        ctypes.byref(state),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if ret != 0:
        return R_np.copy()
    return out.reshape(n, 3, 3)


def _native_liebn_spd(C_np: np.ndarray, eps: float) -> np.ndarray:
    lib = _C_LIB
    n = C_np.shape[0]
    buf = np.ascontiguousarray(C_np.reshape(-1), dtype=np.float64)
    ret = lib.lepaute_liebn_spd_normalize(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(n), float(eps)
    )
    if ret != 0:
        return C_np.copy()
    return buf.reshape(n, 3, 3)


# -- Clifford native bridges -------------------------------------------------

def _native_mv_product(a_np: np.ndarray, b_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = a_np.shape[0]
    out = np.empty((n, 8), dtype=np.float64)
    ma, mb, mo = (
        _geometry.LePauteMultivector(),
        _geometry.LePauteMultivector(),
        _geometry.LePauteMultivector(),
    )
    for i in range(n):
        for j in range(8):
            ma.data[j] = float(a_np[i, j])
            mb.data[j] = float(b_np[i, j])
        lib.lepaute_clifford_product(ctypes.byref(ma), ctypes.byref(mb), ctypes.byref(mo))
        out[i] = np.ctypeslib.as_array(mo.data).copy()
    return out


def _native_mv_unary(name: str, a_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    fn = getattr(lib, name)
    n = a_np.shape[0]
    out = np.empty((n, 8), dtype=np.float64)
    ma, mo = _geometry.LePauteMultivector(), _geometry.LePauteMultivector()
    for i in range(n):
        for j in range(8):
            ma.data[j] = float(a_np[i, j])
        fn(ctypes.byref(ma), ctypes.byref(mo))
        out[i] = np.ctypeslib.as_array(mo.data).copy()
    return out


def _native_mv_grade(a_np: np.ndarray, grade: int) -> np.ndarray:
    lib = _C_LIB
    n = a_np.shape[0]
    out = np.empty((n, 8), dtype=np.float64)
    ma, mo = _geometry.LePauteMultivector(), _geometry.LePauteMultivector()
    for i in range(n):
        for j in range(8):
            ma.data[j] = float(a_np[i, j])
        lib.lepaute_clifford_grade(ctypes.byref(ma), int(grade), ctypes.byref(mo))
        out[i] = np.ctypeslib.as_array(mo.data).copy()
    return out


def _native_mv_scalar_fn(name: str, a_np: np.ndarray, extra=None) -> np.ndarray:
    lib = _C_LIB
    fn = getattr(lib, name)
    n = a_np.shape[0]
    out = np.empty(n, dtype=np.float64)
    ma = _geometry.LePauteMultivector()
    for i in range(n):
        for j in range(8):
            ma.data[j] = float(a_np[i, j])
        if extra is None:
            out[i] = fn(ctypes.byref(ma))
        else:
            out[i] = fn(ctypes.byref(ma), int(extra))
    return out


def _native_mv_rotate(R_np: np.ndarray, a_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    B = a_np.shape[0]
    out = np.empty((B, 8), dtype=np.float64)
    ma, mo = _geometry.LePauteMultivector(), _geometry.LePauteMultivector()
    single_R = R_np.ndim == 2
    for i in range(B):
        R = R_np if single_R else R_np[i]
        r = np.ascontiguousarray(R, dtype=np.float64)
        for j in range(8):
            ma.data[j] = float(a_np[i, j])
        lib.lepaute_clifford_rotate(
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(ma),
            ctypes.byref(mo),
        )
        out[i] = np.ctypeslib.as_array(mo.data).copy()
    return out


def _native_mv_pool(a_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    n = a_np.shape[0]
    arr_type = _geometry.LePauteMultivector * max(n, 1)
    batch = arr_type()
    for i in range(n):
        for j in range(8):
            batch[i].data[j] = float(a_np[i, j])
    pooled = _geometry.LePauteMultivector()
    lib.lepaute_clifford_pool(batch, int(n), ctypes.byref(pooled))
    return np.ctypeslib.as_array(pooled.data).copy()


def _native_mv_chirality(a_np: np.ndarray) -> float:
    lib = _C_LIB
    n = a_np.shape[0]
    arr_type = _geometry.LePauteMultivector * max(n, 1)
    batch = arr_type()
    for i in range(n):
        for j in range(8):
            batch[i].data[j] = float(a_np[i, j])
    return float(lib.lepaute_clifford_chirality(batch, int(n)))


def _native_flow_propagate(T0_np: np.ndarray, twist_np: np.ndarray, dt: float) -> np.ndarray:
    lib = _C_LIB
    B = T0_np.shape[0]
    out = np.empty((B, 4, 4), dtype=np.float64)
    T = _geometry.LePauteSe3()
    To = _geometry.LePauteSe3()
    for i in range(B):
        T = _se3_to_struct(T0_np[i])
        tw = np.ascontiguousarray(twist_np[i], dtype=np.float64)
        lib.lepaute_flow_propagate(
            ctypes.byref(T),
            tw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(dt),
            ctypes.byref(To),
        )
        out[i] = _struct_to_se3(To)
    return out


def _native_flow_adjoint(twist_np: np.ndarray, g_np: np.ndarray) -> np.ndarray:
    lib = _C_LIB
    B = g_np.shape[0]
    out = np.empty((B, 6), dtype=np.float64)
    G = _geometry.LePauteSe3()
    for i in range(B):
        G = _se3_to_struct(g_np[i])
        tw = np.ascontiguousarray(twist_np[i], dtype=np.float64)
        res = np.empty(6, dtype=np.float64)
        lib.lepaute_flow_adjoint_twist(
            ctypes.byref(G),
            tw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        out[i] = res
    return out


def _native_flow_update(
    T0_np: np.ndarray,
    twist_np: np.ndarray,
    dt: float,
    T_obs_np: np.ndarray,
    alpha_np: np.ndarray,
) -> np.ndarray:
    lib = _C_LIB
    B = T0_np.shape[0]
    out = np.empty((B, 4, 4), dtype=np.float64)
    T = _geometry.LePauteSe3()
    Tob = _geometry.LePauteSe3()
    To = _geometry.LePauteSe3()
    for i in range(B):
        T = _se3_to_struct(T0_np[i])
        Tob = _se3_to_struct(T_obs_np[i])
        tw = np.ascontiguousarray(twist_np[i], dtype=np.float64)
        lib.lepaute_flow_equivariant_update(
            ctypes.byref(T),
            tw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(dt),
            ctypes.byref(Tob),
            float(alpha_np[i]),
            ctypes.byref(To),
        )
        out[i] = _struct_to_se3(To)
    return out


def _native_prune_mask(
    importance_np: np.ndarray, n_groups: int, group_size: int, target_ratio: float
) -> Tuple[np.ndarray, int]:
    lib = _C_LIB
    imp = np.ascontiguousarray(importance_np, dtype=np.float64).ravel()
    mask = (ctypes.c_int * int(n_groups))()
    pruned = lib.lepaute_equivariant_prune_mask(
        imp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n_groups),
        int(group_size),
        float(target_ratio),
        mask,
    )
    return np.ctypeslib.as_array(mask).astype(bool).copy(), int(pruned)


# ===========================================================================
# 5. Sim(3) — torch algebra
# ===========================================================================

def _so3_exp_torch(phi: torch.Tensor) -> torch.Tensor:
    theta_sq = (phi * phi).sum(dim=-1, keepdim=True)
    # clamp before the sqrt: d sqrt(0) is inf, which would turn the
    # ``where``-masked branches into NaN gradients.
    theta = torch.sqrt(torch.clamp(theta_sq, min=1e-20))
    small = theta < 1e-4
    theta_safe = torch.clamp(theta, min=1e-8)
    K = _skew_batch(phi)
    K2 = K @ K
    A_small = (
        1.0
        - theta_sq / 6.0
        + theta_sq ** 2 / 120.0
        - theta_sq ** 3 / 5040.0
    )
    B_small = (
        0.5
        - theta_sq / 24.0
        + theta_sq ** 2 / 720.0
        - theta_sq ** 3 / 40320.0
    )
    A = torch.where(small, A_small, torch.sin(theta_safe) / theta_safe)
    Bc = torch.where(small, B_small, (1.0 - torch.cos(theta_safe)) / (theta_safe ** 2))
    I = _eye_like(phi, 3).expand(K.shape)
    return I + A.unsqueeze(-1) * K + Bc.unsqueeze(-1) * K2


def _so3_log_torch(R: torch.Tensor) -> torch.Tensor:
    """Robust SO(3) log via quaternion extraction (works near 0 and pi)."""
    shape = R.shape
    Rs = R.reshape(-1, 3, 3)
    R00, R01, R02 = Rs[:, 0, 0], Rs[:, 0, 1], Rs[:, 0, 2]
    R10, R11, R12 = Rs[:, 1, 0], Rs[:, 1, 1], Rs[:, 1, 2]
    R20, R21, R22 = Rs[:, 2, 0], Rs[:, 2, 1], Rs[:, 2, 2]
    tr = R00 + R11 + R22

    tiny = 1e-30
    # branch 0: trace > 0
    r0 = torch.sqrt(torch.clamp(1.0 + tr, min=0.0))
    inv0 = torch.where(r0 > 1e-12, 0.5 / torch.clamp(r0, min=tiny), torch.zeros_like(r0))
    w0 = 0.5 * r0
    x0 = (R21 - R12) * inv0
    y0 = (R02 - R20) * inv0
    z0 = (R10 - R01) * inv0

    # branch 1: R00 dominant
    r1 = torch.sqrt(torch.clamp(1.0 + R00 - R11 - R22, min=0.0))
    inv1 = torch.where(r1 > 1e-12, 0.5 / torch.clamp(r1, min=tiny), torch.zeros_like(r1))
    x1 = 0.5 * r1
    w1 = (R21 - R12) * inv1
    y1 = (R01 + R10) * inv1
    z1 = (R02 + R20) * inv1

    # branch 2: R11 dominant
    r2 = torch.sqrt(torch.clamp(1.0 + R11 - R00 - R22, min=0.0))
    inv2 = torch.where(r2 > 1e-12, 0.5 / torch.clamp(r2, min=tiny), torch.zeros_like(r2))
    y2 = 0.5 * r2
    w2 = (R02 - R20) * inv2
    x2 = (R01 + R10) * inv2
    z2 = (R12 + R21) * inv2

    # branch 3: R22 dominant
    r3 = torch.sqrt(torch.clamp(1.0 + R22 - R00 - R11, min=0.0))
    inv3 = torch.where(r3 > 1e-12, 0.5 / torch.clamp(r3, min=tiny), torch.zeros_like(r3))
    z3 = 0.5 * r3
    w3 = (R10 - R01) * inv3
    x3 = (R02 + R20) * inv3
    y3 = (R12 + R21) * inv3

    b0 = tr > 0.0
    b1 = (~b0) & (R00 > R11) & (R00 > R22)
    b2 = (~b0) & (~b1) & (R11 > R22)
    b3 = ~(b0 | b1 | b2)

    def pick(a0, a1, a2, a3):
        return torch.where(b0, a0, torch.where(b1, a1, torch.where(b2, a2, a3)))

    w = pick(w0, w1, w2, w3)
    x = pick(x0, x1, x2, x3)
    y = pick(y0, y1, y2, y3)
    z = pick(z0, z1, z2, z3)

    norm = torch.sqrt(torch.clamp(w * w + x * x + y * y + z * z, min=tiny))
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    sign = torch.where(w < 0.0, -torch.ones_like(w), torch.ones_like(w))
    w, x, y, z = w * sign, x * sign, y * sign, z * sign

    vnorm = torch.sqrt(torch.clamp(x * x + y * y + z * z, min=0.0))
    angle = 2.0 * torch.atan2(vnorm, torch.clamp(w, min=-1.0, max=1.0))
    scale = torch.where(
        vnorm > 1e-12,
        angle / torch.clamp(vnorm, min=tiny),
        torch.full_like(vnorm, 2.0),
    )
    phi = torch.stack([x, y, z], dim=-1) * scale.unsqueeze(-1)
    return phi.reshape(shape[:-2] + (3,))


def _so3_left_jacobian_torch(phi: torch.Tensor) -> torch.Tensor:
    theta_sq = (phi * phi).sum(dim=-1, keepdim=True)
    # clamp before the sqrt: d sqrt(0) is inf, which would turn the
    # ``where``-masked branches into NaN gradients.
    theta = torch.sqrt(torch.clamp(theta_sq, min=1e-20))
    small = theta < 1e-4
    theta_safe = torch.clamp(theta, min=1e-8)
    K = _skew_batch(phi)
    K2 = K @ K
    B_small = (
        0.5
        - theta_sq / 24.0
        + theta_sq ** 2 / 720.0
        - theta_sq ** 3 / 40320.0
    )
    C_small = (
        1.0 / 6.0
        - theta_sq / 120.0
        + theta_sq ** 2 / 5040.0
        - theta_sq ** 3 / 362880.0
    )
    Bc = torch.where(small, B_small, (1.0 - torch.cos(theta_safe)) / (theta_safe ** 2))
    C = torch.where(
        small, C_small, (theta_safe - torch.sin(theta_safe)) / (theta_safe ** 3)
    )
    I = _eye_like(phi, 3).expand(K.shape)
    return I + Bc.unsqueeze(-1) * K + C.unsqueeze(-1) * K2


def _so3_left_jacobian_inv_torch(phi: torch.Tensor) -> torch.Tensor:
    theta_sq = (phi * phi).sum(dim=-1, keepdim=True)
    # clamp before the sqrt: d sqrt(0) is inf, which would turn the
    # ``where``-masked branches into NaN gradients.
    theta = torch.sqrt(torch.clamp(theta_sq, min=1e-20))
    small = theta < 1e-4
    theta_safe = torch.clamp(theta, min=1e-8)
    K = _skew_batch(phi)
    K2 = K @ K
    C_small = 1.0 / 12.0 + theta_sq / 180.0 + theta_sq ** 2 / 7560.0
    half = theta_safe * 0.5
    C_large = (
        1.0
        - (theta_safe * torch.cos(half)) / (2.0 * torch.sin(half))
    ) / (theta_safe ** 2)
    C = torch.where(small, C_small, C_large)
    I = _eye_like(phi, 3).expand(K.shape)
    return I - 0.5 * K + C.unsqueeze(-1) * K2


def _expm1_over_x(x: torch.Tensor) -> torch.Tensor:
    """``(e^x - 1) / x`` with the exact limit ``1`` at ``x = 0``."""
    small = torch.abs(x) < 1e-12
    x_safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(
        small,
        1.0 + 0.5 * x + x * x / 6.0 + x * x * x / 24.0,
        torch.expm1(x_safe) / x_safe,
    )


def _exp_moments(x: torch.Tensor, k_max: int = 10) -> torch.Tensor:
    """Moments ``M_k = int_0^1 e^{x u} u^k du`` for ``k = 0..k_max`` -> (..., k_max+1).

    Taylor branch for ``|x| < 0.1`` (no cancellation), recurrence
    ``M_k = (e^x - k M_{k-1}) / x`` elsewhere.
    """
    n_terms = 10
    powers = [torch.ones_like(x)]
    for j in range(1, n_terms):
        powers.append(powers[-1] * x / float(j))
    sp = torch.stack(powers, dim=-1)  # (..., n_terms), x^j / j!
    j_idx = torch.arange(n_terms, dtype=x.dtype, device=x.device)
    k_idx = torch.arange(k_max + 1, dtype=x.dtype, device=x.device)
    denom = 1.0 / (j_idx.reshape(-1, 1) + k_idx.reshape(1, -1) + 1.0)
    m_taylor = torch.einsum("...j,jk->...k", sp, denom)

    use_taylor = torch.abs(x) < 0.1
    # Evaluate the recurrence on a safe input so the *unselected* branch can
    # never produce inf/NaN (which would poison the ``where`` gradient).
    x_rec = torch.where(use_taylor, torch.ones_like(x), x)
    e = torch.exp(x_rec)
    m_rec = [_expm1_over_x(x_rec)]
    for k in range(1, k_max + 1):
        m_rec.append((e - float(k) * m_rec[-1]) / x_rec)
    m_rec = torch.stack(m_rec, dim=-1)

    return torch.where(use_taylor.unsqueeze(-1), m_taylor, m_rec)


def _sim3_exp_W_torch(phi: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """``W(phi, sigma) = int_0^1 e^{s u} exp(u phi^) du`` for the true Sim(3) exp.

    Written as ``W = a I + b K + c K^2`` with ``K = [phi]_x``; the coefficient
    formulas are the closed form of the integral (stable branches for small
    ``|phi|`` via the moment expansion and for ``sigma -> 0`` via ``expm1``).
    """
    t = torch.sqrt(torch.clamp((phi * phi).sum(dim=-1), min=1e-20))
    s = sigma
    K = _skew_batch(phi)
    K2 = K @ K
    I3 = _eye_like(phi, 3).expand(K.shape)

    a = _expm1_over_x(s)

    moments = _exp_moments(s, 10)  # (..., 11)
    M = [moments[..., k] for k in range(11)]
    t2 = t * t
    t4, t6, t8 = t2 * t2, t2 ** 3, t2 ** 4
    b_series = (
        M[1]
        - t2 * M[3] / 6.0
        + t4 * M[5] / 120.0
        - t6 * M[7] / 5040.0
        + t8 * M[9] / 362880.0
    )
    c_series = (
        M[2] / 2.0
        - t2 * M[4] / 24.0
        + t4 * M[6] / 720.0
        - t6 * M[8] / 40320.0
        + t8 * M[10] / 3628800.0
    )

    use_series = t < 0.1
    # Evaluate the closed-form branch on safe inputs where the moment series is
    # used, so its (unselected) values and gradients stay finite.
    t_safe = torch.clamp(t, min=1e-8)
    t_gen = torch.where(use_series, torch.ones_like(t_safe), t_safe)
    s_gen = torch.where(use_series, torch.zeros_like(s), s)
    sin_t = torch.sin(t_gen)
    cos_t = torch.cos(t_gen)
    e = torch.exp(s_gen)
    s2t2 = s_gen * s_gen + t_gen * t_gen
    b_gen = (e * (s_gen * sin_t - t_gen * cos_t) + t_gen) / (t_gen * s2t2)
    c_gen = (
        a - (e * (s_gen * cos_t + t_gen * sin_t) - s_gen) / s2t2
    ) / (t_gen * t_gen)

    b = torch.where(use_series, b_series, b_gen)
    c = torch.where(use_series, c_series, c_gen)

    if a.dim() == 0:
        return a * I3 + b * K + c * K2
    return (
        a.unsqueeze(-1).unsqueeze(-1) * I3
        + b.unsqueeze(-1).unsqueeze(-1) * K
        + c.unsqueeze(-1).unsqueeze(-1) * K2
    )


def _sim3_exp_torch(xi: torch.Tensor) -> torch.Tensor:
    """True 4x4 matrix exponential of the Sim(3) algebra element.

    ``exp([rho, phi, sigma]) = [[e^sigma R(phi), W(phi, sigma) rho], [0, 1]]``
    with ``W = int_0^1 e^{sigma u} exp(u phi^) du`` — this is a one-parameter
    subgroup, so ``exp((t1+t2) xi) = exp(t1 xi) exp(t2 xi)`` and
    ``exp(Ad_S xi) = S exp(xi) S^-1`` hold exactly.
    """
    rho, phi, sigma = xi[..., :3], xi[..., 3:6], xi[..., 6]
    s = torch.exp(sigma)
    R = _so3_exp_torch(phi)
    W = _sim3_exp_W_torch(phi, sigma)
    trans = (W @ rho.unsqueeze(-1)).squeeze(-1)
    top = torch.cat([s.unsqueeze(-1).unsqueeze(-1) * R, trans.unsqueeze(-1)], dim=-1)
    bottom = torch.zeros(
        xi.shape[:-1] + (1, 4), dtype=xi.dtype, device=xi.device
    ).clone()
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], dim=-2)


def _sim3_log_torch(S: torch.Tensor) -> torch.Tensor:
    A = S[..., :3, :3]
    t = S[..., :3, 3]
    s = _scale_from_matrix(A)
    R = A / s.unsqueeze(-1).unsqueeze(-1)
    phi = _so3_log_torch(R)
    sigma = torch.log(torch.clamp(s.abs(), min=1e-300))
    W = _sim3_exp_W_torch(phi, sigma)
    # solve W(phi, sigma) rho = t (W is invertible for the true exponential)
    rho = torch.linalg.solve(W, t.unsqueeze(-1)).squeeze(-1)
    return torch.cat([rho, phi, sigma.unsqueeze(-1)], dim=-1)


def _detect_stale_sim3_kernel() -> bool:
    """Detect a native Sim(3) kernel built against the old decoupled exp.

    The numerical contract requires the *true* 4x4 matrix exponential (one-parameter
    subgroup).  A workspace may still hold a stale ``liblepaute_core`` that
    implements the earlier ``e^sigma Jl(phi)`` chart; using it would silently
    produce non-equivariant Sim(3) predictions.  We detect that once at import
    and keep the (correct) Python fallback until the library is rebuilt.
    """
    if not (HAS_C_REALGEOM and _C_LIB is not None):
        return False
    try:
        xi_np = np.array(
            [[0.2, -0.1, 0.3, 0.4, 0.5, -0.6, 0.7]], dtype=np.float64
        )
        py = _sim3_exp_torch(torch.from_numpy(xi_np)).numpy()
        c = _native_sim3_exp(xi_np)
        return bool(np.abs(py - c).max() > 1e-7)
    except Exception:  # pragma: no cover - defensive
        return False


_C_SIM3_STALE: bool = _detect_stale_sim3_kernel()


def _can_native_sim3(native: Optional[bool], *tensors) -> bool:
    return (not _C_SIM3_STALE) and _can_native(native, *tensors)


def _sim3_mul_torch(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    if A.dim() > 3 or B.dim() > 3:  # pragma: no cover - contract is batch-first
        raise ValueError("sim3_mul expects (B,4,4) tensors")
    if A.shape[0] != B.shape[0]:
        if A.shape[0] == 1:
            A = A.expand(B.shape[0], -1, -1)
        elif B.shape[0] == 1:
            B = B.expand(A.shape[0], -1, -1)
        else:
            raise ValueError("sim3_mul batch sizes differ and neither is 1")
    return torch.bmm(A, B)


def _sim3_inv_torch(S: torch.Tensor) -> torch.Tensor:
    A = S[..., :3, :3]
    t = S[..., :3, 3]
    s = _scale_from_matrix(A)
    R = A / s.unsqueeze(-1).unsqueeze(-1)
    R_inv = R.transpose(-1, -2) / s.unsqueeze(-1).unsqueeze(-1)
    t_inv = -(R_inv @ t.unsqueeze(-1)).squeeze(-1)
    return _build_homogeneous(R_inv, t_inv)


def _sim3_scale_torch(S: torch.Tensor) -> torch.Tensor:
    return _scale_from_matrix(S[..., :3, :3])


def _sim3_adjoint_torch(S: torch.Tensor) -> torch.Tensor:
    A = S[..., :3, :3]
    t = S[..., :3, 3]
    s = _scale_from_matrix(A)
    R = A / s.unsqueeze(-1).unsqueeze(-1)
    t_hat = _skew_batch(t)
    Ad = torch.zeros(
        S.shape[:-2] + (7, 7), dtype=S.dtype, device=S.device
    )
    Ad = Ad.clone()
    Ad[..., :3, :3] = s.unsqueeze(-1).unsqueeze(-1) * R
    Ad[..., :3, 3:6] = t_hat @ R
    Ad[..., :3, 6] = -t
    Ad[..., 3:6, 3:6] = R
    Ad[..., 6, 6] = 1.0
    return Ad


def sim3_exp(xi, *, native: Optional[bool] = None) -> torch.Tensor:
    """``S = exp(xi)`` for Sim(3) tangents ``xi`` (..., 7) -> (..., 4, 4)."""
    t = _as_tensor(xi)
    single = t.dim() == 1
    if single:
        t = t.unsqueeze(0)
    if _can_native_sim3(native, t):
        try:
            out = _from_np(_native_sim3_exp(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover - defensive native fallback
            pass
    with mps_safe(t.device):
        out = _sim3_exp_torch(t)
    return out.squeeze(0) if single else out


def sim3_log(S, *, native: Optional[bool] = None) -> torch.Tensor:
    """Inverse of :func:`sim3_exp`: (..., 4, 4) -> (..., 7)."""
    t = _as_tensor(S)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native_sim3(native, t):
        try:
            out = _from_np(_native_sim3_log(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        out = _sim3_log_torch(t)
    return out.squeeze(0) if single else out


def sim3_mul(A, B, *, native: Optional[bool] = None) -> torch.Tensor:
    """Group product ``A @ B`` of Sim(3) poses (..., 4, 4)."""
    a, b = _as_tensor(A), _as_tensor(B)
    single_a, single_b = a.dim() == 2, b.dim() == 2
    if single_a:
        a = a.unsqueeze(0)
    if single_b:
        b = b.unsqueeze(0)
    if a.shape[0] != b.shape[0]:
        n = max(a.shape[0], b.shape[0])
        if a.shape[0] == 1:
            a = a.expand(n, -1, -1)
        if b.shape[0] == 1:
            b = b.expand(n, -1, -1)
    if _can_native(native, a, b):
        try:
            out = _from_np(_native_sim3_mul(_np64(a), _np64(b)), a)
            return out.squeeze(0) if (single_a and single_b) else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(a.device):
        out = _sim3_mul_torch(a, b)
    return out.squeeze(0) if (single_a and single_b) else out


def sim3_inv(S, *, native: Optional[bool] = None) -> torch.Tensor:
    """Group inverse of Sim(3) poses (..., 4, 4)."""
    t = _as_tensor(S)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            out = _from_np(_native_sim3_inv(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        out = _sim3_inv_torch(t)
    return out.squeeze(0) if single else out


def sim3_adjoint(S, *, native: Optional[bool] = None) -> torch.Tensor:
    """Closed-form 7x7 Sim(3) adjoint, tangent order ``[rho, phi, sigma]``."""
    t = _as_tensor(S)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            out = _from_np(_native_sim3_adjoint(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        out = _sim3_adjoint_torch(t)
    return out.squeeze(0) if single else out


def sim3_scale(S, *, native: Optional[bool] = None) -> torch.Tensor:
    """Scale factor ``s = det(A)^(1/3)`` of Sim(3) poses -> (...,)."""
    t = _as_tensor(S)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            out = _from_np(_native_sim3_scale(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    out = _sim3_scale_torch(t)
    return out.squeeze(0) if single else out


def sim3_from_se3(T, scale, *, native: Optional[bool] = None) -> torch.Tensor:
    """Build ``[[s R, t], [0, 1]]`` from an SE(3) pose and a scale."""
    T_t = _as_tensor(T)
    single = T_t.dim() == 2
    if single:
        T_t = T_t.unsqueeze(0)
    if not torch.is_tensor(scale):
        scale = torch.as_tensor(scale, dtype=T_t.dtype, device=T_t.device)
    scale = scale.to(dtype=T_t.dtype, device=T_t.device)
    if scale.numel() == 1:
        scale = scale.reshape(1).repeat(T_t.shape[0])
    else:
        scale = scale.reshape(-1)
    if scale.shape[0] != T_t.shape[0]:
        raise ValueError("sim3_from_se3: scale batch size mismatch")
    if _can_native(native, T_t, scale):
        try:
            out = _from_np(
                _native_sim3_from_se3(_np64(T_t), _np64(scale)), T_t
            )
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(T_t.device):
        s = scale.unsqueeze(-1).unsqueeze(-1)
        top = torch.cat(
            [s * T_t[..., :3, :3], T_t[..., :3, 3].unsqueeze(-1)], dim=-1
        )
        bottom = torch.zeros(
            T_t.shape[:-2] + (1, 4), dtype=T_t.dtype, device=T_t.device
        ).clone()
        bottom[..., 0, 3] = 1.0
        out = torch.cat([top, bottom], dim=-2)
    return out.squeeze(0) if single else out


def sim3_to_se3(S, *, native: Optional[bool] = None):
    """``(T, scale)`` from Sim(3) poses: ``T = [[R, t], [0, 1]]``, ``s``."""
    t = _as_tensor(S)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            T_np, s_np = _native_sim3_to_se3(_np64(t))
            T_out = _from_np(T_np, t)
            s_out = _from_np(s_np, t)
            if single:
                return T_out.squeeze(0), s_out.squeeze(0)
            return T_out, s_out
        except Exception:  # pragma: no cover
            pass
    scale = _sim3_scale_torch(t)
    R = t[..., :3, :3] / scale.unsqueeze(-1).unsqueeze(-1)
    T_out = _build_homogeneous(R, t[..., :3, 3])
    if single:
        return T_out.squeeze(0), scale.squeeze(0)
    return T_out, scale


def sim3_consistency_residual(A, B, AB, *, native: Optional[bool] = None) -> torch.Tensor:
    """Flow6D structural residual ``(B, 3)`` for the triple ``(A, B, AB)``.

    ``[ ||AB - A B||_F/4, ||A A^-1 - I||_F/4, ||A3 A3^T/sc^2 - I||_F/3 ]``
    where ``A3`` is the top-left 3x3 block and ``sc`` the Sim(3) scale.  The
    third term detects a corrupted / non-rotation 3x3 block (the naive
    determinant ratio is identically ~0 for any scaled matrix).
    """
    a, b, ab = _as_tensor(A), _as_tensor(B), _as_tensor(AB)
    single = a.dim() == 2
    if single:
        a, b, ab = a.unsqueeze(0), b.unsqueeze(0), ab.unsqueeze(0)
    if _can_native_sim3(native, a, b, ab):
        try:
            out = _from_np(
                _native_sim3_consistency(_np64(a), _np64(b), _np64(ab)), a
            )
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(a.device):
        e0 = _safe_fro_norm(ab - _sim3_mul_torch(a, b)) / 4.0
        eye4 = _eye_like(a, 4).expand_as(a)
        a_inv = _sim3_inv_torch(a)
        e1 = _safe_fro_norm(_sim3_mul_torch(a, a_inv) - eye4) / 4.0
        s = _sim3_scale_torch(a)
        A3 = a[..., :3, :3]
        gram = A3 @ A3.transpose(-1, -2)
        eye3 = _eye_like(a, 3).expand_as(gram)
        sc2 = torch.clamp(s * s, min=1e-300).unsqueeze(-1).unsqueeze(-1)
        e2 = _safe_fro_norm(gram / sc2 - eye3) / 3.0
        out = torch.stack([e0, e1, e2], dim=-1)
    return out.squeeze(0) if single else out


def sim3_relative_scale(A, B, *, native: Optional[bool] = None) -> torch.Tensor:
    """``log(s_A / s_B)`` for pairs of Sim(3) poses -> (...,)."""
    a, b = _as_tensor(A), _as_tensor(B)
    single = a.dim() == 2
    if single:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    if _can_native(native, a, b):
        try:
            out = _from_np(_native_sim3_relative_scale(_np64(a), _np64(b)), a)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    s_a = _sim3_scale_torch(a).abs().clamp_min(1e-300)
    s_b = _sim3_scale_torch(b).abs().clamp_min(1e-300)
    out = torch.log(s_a) - torch.log(s_b)
    return out.squeeze(0) if single else out


# -- NumPy conveniences ------------------------------------------------------

def sim3_exp_np(xi7):
    """NumPy ``exp``: (7,) -> (4, 4) or (B, 7) -> (B, 4, 4)."""
    arr = np.asarray(xi7, dtype=np.float64)
    single = arr.ndim == 1
    t = torch.from_numpy(arr.reshape(1, 7) if single else arr)
    out = sim3_exp(t).detach().cpu().numpy()
    return out.reshape(4, 4) if single else out


def sim3_log_np(S4):
    """NumPy ``log``: (4, 4) -> (7,) or (B, 4, 4) -> (B, 7)."""
    arr = np.asarray(S4, dtype=np.float64)
    single = arr.ndim == 2
    t = torch.from_numpy(arr.reshape(1, 4, 4) if single else arr)
    out = sim3_log(t).detach().cpu().numpy()
    return out.reshape(7) if single else out


def sim3_adjoint_np(S4):
    """NumPy adjoint: (4, 4) -> (7, 7) or (B, 4, 4) -> (B, 7, 7)."""
    arr = np.asarray(S4, dtype=np.float64)
    single = arr.ndim == 2
    t = torch.from_numpy(arr.reshape(1, 4, 4) if single else arr)
    out = sim3_adjoint(t).detach().cpu().numpy()
    return out.reshape(7, 7) if single else out


# ===========================================================================
# 6a. SO(3) helpers and LieBN
# ===========================================================================

def so3_exp(phi, *, native: Optional[bool] = None) -> torch.Tensor:
    """Rodrigues exponential: ``phi`` (..., 3) -> rotation matrices (..., 3, 3)."""
    t = _as_tensor(phi)
    single = t.dim() == 1
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            out = _from_np(_native_so3_exp(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        out = _so3_exp_torch(t)
    return out.squeeze(0) if single else out


def so3_log(R, *, native: Optional[bool] = None) -> torch.Tensor:
    """SO(3) logarithm: (..., 3, 3) -> (..., 3), robust near 0 and pi."""
    t = _as_tensor(R)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            out = _from_np(_native_so3_log(_np64(t)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        out = _so3_log_torch(t)
    return out.squeeze(0) if single else out


def _so3_mean_torch(R: torch.Tensor, iters: int = 60, tol: float = 1e-14) -> torch.Tensor:
    """Karcher (geodesic) mean of (B,3,3) rotations, computed in float64."""
    dtype = R.dtype
    R64 = R.double()
    if R64.shape[0] == 0:
        return torch.eye(3, dtype=dtype, device=R.device)
    R_bar = R64[0]
    for _ in range(iters):
        rel = R_bar.unsqueeze(0).transpose(-1, -2) @ R64
        phi = _so3_log_torch(rel)
        delta = phi.mean(dim=0)
        if float(delta.norm()) < tol:
            break
        R_bar = R_bar @ _so3_exp_torch(delta.unsqueeze(0))[0]
    return R_bar.to(dtype)


def so3_geodesic_mean(R, *, native: Optional[bool] = None) -> torch.Tensor:
    """Karcher mean of a batch of rotations -> (3, 3)."""
    t = _as_tensor(R)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            return _from_np(_native_so3_mean(_np64(t)), t)
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        return _so3_mean_torch(t)


def so3_geodesic_distance(R1, R2, *, native: Optional[bool] = None) -> torch.Tensor:
    """Geodesic distance ``||log(R1^T R2)||`` between rotation batches -> (B,)."""
    a, b = _as_tensor(R1), _as_tensor(R2)
    single = a.dim() == 2
    if single:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    if _can_native(native, a, b):
        try:
            out = _from_np(_native_so3_distance(_np64(a), _np64(b)), a)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    rel = a.transpose(-1, -2) @ b
    out = _so3_log_torch(rel).norm(dim=-1)
    return out.squeeze(0) if single else out


def liebn_normalize_so3(
    R, eps: float = 1e-6, *, native: Optional[bool] = None
):
    """LieBN on SO(3): normalise a batch to zero tangent mean / unit variance.

    Returns ``(R_norm, mean (3,3), var (3,))`` where ``mean`` is the batch
    Karcher mean, ``phi_i = log(mean^T R_i)`` and
    ``R_i <- mean exp((phi_i - mean_phi) / sqrt(var + eps))``.
    """
    t = _as_tensor(R)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    R_in = t
    with mps_safe(t.device):
        mean = _so3_mean_torch(t)
        rel = mean.unsqueeze(0).transpose(-1, -2) @ t
        phi = _so3_log_torch(rel)
        mean_phi = phi.mean(dim=0, keepdim=True)
        var = ((phi - mean_phi) ** 2).mean(dim=0)
        scale = torch.sqrt(var + float(eps)).unsqueeze(0)
        R_norm = mean.unsqueeze(0) @ _so3_exp_torch((phi - mean_phi) / scale)
    if _can_native(native, R_in):
        try:
            R_norm = _from_np(_native_liebn_normalize(_np64(R_in), float(eps)), R_in)
        except Exception:  # pragma: no cover
            pass
    if single:
        return R_norm.squeeze(0), mean, var
    return R_norm, mean, var


def liebn_apply_so3(
    R, mean, var, eps: float = 1e-6, *, native: Optional[bool] = None
) -> torch.Tensor:
    """Frozen-statistics LieBN inference: ``mean exp(phi / sqrt(var+eps))``."""
    t = _as_tensor(R)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    mean_t = _as_tensor(mean)
    var_t = _as_tensor(var).to(dtype=t.dtype, device=t.device)
    if _can_native(native, t):
        try:
            out = _from_np(
                _native_liebn_apply(_np64(t), _np64(mean_t), _np64(var_t), float(eps)),
                t,
            )
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        phi = _so3_log_torch(mean_t.unsqueeze(0).transpose(-1, -2) @ t)
        scale = torch.sqrt(var_t.clamp_min(0.0) + float(eps)).unsqueeze(0)
        out = mean_t.unsqueeze(0) @ _so3_exp_torch(phi / scale)
    return out.squeeze(0) if single else out


# -- SPD helpers -------------------------------------------------------------

def _spd_pow(C: torch.Tensor, p: float) -> torch.Tensor:
    """Matrix power ``C^p`` of (..., 3, 3) SPD matrices via eigh."""
    vals, vecs = torch.linalg.eigh(C)
    vals = torch.clamp(vals, min=1e-300)
    powered = vals.pow(p)
    return (vecs * powered.unsqueeze(-2)) @ vecs.transpose(-1, -2)


def _spd_log(C: torch.Tensor) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(C)
    logv = torch.log(torch.clamp(vals, min=1e-300))
    return (vecs * logv.unsqueeze(-2)) @ vecs.transpose(-1, -2)


def _spd_exp(S: torch.Tensor) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(S)
    expv = torch.exp(vals)
    return (vecs * expv.unsqueeze(-2)) @ vecs.transpose(-1, -2)


def _spd_karcher_mean(C: torch.Tensor, iters: int = 30, tol: float = 1e-12) -> torch.Tensor:
    dtype = C.dtype
    C64 = C.double()
    if C64.shape[0] == 0:
        return torch.eye(3, dtype=dtype, device=C.device)
    M = C64.mean(dim=0)
    for _ in range(iters):
        M_inv_sqrt = _spd_pow(M.unsqueeze(0), -0.5)[0]
        M_sqrt = _spd_pow(M.unsqueeze(0), 0.5)[0]
        whitened = M_inv_sqrt.unsqueeze(0) @ C64 @ M_inv_sqrt.unsqueeze(0)
        delta = _spd_log(whitened).mean(dim=0)
        M = M_sqrt @ _spd_exp(delta) @ M_sqrt
        if float(delta.norm()) < tol:
            break
    return M.to(dtype)


def liebn_spd_normalize(C, eps: float = 1e-6, *, native: Optional[bool] = None) -> torch.Tensor:
    """Affine-invariant whitening of a batch of SPD 3x3 matrices."""
    t = _as_tensor(C)
    single = t.dim() == 2
    if single:
        t = t.unsqueeze(0)
    if _can_native(native, t):
        try:
            out = _from_np(_native_liebn_spd(_np64(t), float(eps)), t)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        M = _spd_karcher_mean(t)
        M_inv_sqrt = _spd_pow(M.unsqueeze(0), -0.5)
        sym = 0.5 * (t + t.transpose(-1, -2))
        out = M_inv_sqrt @ sym @ M_inv_sqrt
    return out.squeeze(0) if single else out


@dataclass
class LieBNStats:
    """Running statistics for manifold (SO(3)) batch normalisation.

    ``mean`` / ``var`` are optional so ``LieBNStats()`` can bootstrap itself
    from the first :meth:`normalize_so3` call; positional construction
    (``LieBNStats(mean, var)``) is also supported.
    """

    mean: Optional[torch.Tensor] = None
    var: Optional[torch.Tensor] = None
    momentum: float = 0.1
    count: int = 0
    initialized: bool = False

    def normalize_so3(self, R, eps: float = 1e-6) -> torch.Tensor:
        R_norm, batch_mean, batch_var = liebn_normalize_so3(R, eps=eps)
        with torch.no_grad():
            bm = batch_mean.detach()
            bv = batch_var.detach()
            if not self.initialized or self.mean is None:
                self.mean = bm.clone()
                self.var = bv.clone()
            else:
                old = self.mean.to(device=bm.device, dtype=bm.dtype)
                delta = _so3_log_torch(
                    old.unsqueeze(0).transpose(-1, -2) @ bm.unsqueeze(0)
                )[0]
                self.mean = (old @ _so3_exp_torch(delta.unsqueeze(0))[0]).detach()
                self.var = (
                    (1.0 - float(self.momentum)) * self.var.to(bv)
                    + float(self.momentum) * bv
                ).detach()
            self.count += 1
            self.initialized = True
        return R_norm

    def apply_so3(self, R, eps: float = 1e-6) -> torch.Tensor:
        if not self.initialized or self.mean is None:
            _, mean, var = liebn_normalize_so3(R, eps=eps)
            if not self.initialized:
                with torch.no_grad():
                    self.mean = mean.detach().clone()
                    self.var = var.detach().clone()
                    self.count += 1
                    self.initialized = True
            return liebn_apply_so3(R, mean, var, eps=eps)
        return liebn_apply_so3(R, self.mean, self.var, eps=eps)


# ===========================================================================
# 4. Clifford algebra Cl(3,0) — batched torch
# ===========================================================================

def _build_clifford_table() -> np.ndarray:
    """Multiplication table ``M[k, i, j]`` with ``e_i e_j = sum_k M[k,i,j] e_k``.

    Basis order: ``[1, e1, e2, e3, e12, e13, e23, e123]``.
    """
    masks = [0, 1, 2, 4, 3, 5, 6, 7]  # blade -> bit mask over (e1, e2, e3)
    index_of_mask = {m: i for i, m in enumerate(masks)}
    table = np.zeros((8, 8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            a, b = masks[i], masks[j]
            inversions = 0
            for abit in range(3):
                if a & (1 << abit):
                    for bbit in range(3):
                        if (b & (1 << bbit)) and abit > bbit:
                            inversions += 1
            sign = -1.0 if (inversions % 2) else 1.0
            k = index_of_mask[a ^ b]
            table[k, i, j] = sign
    return table


_CLIFFORD_TABLE = _build_clifford_table()
_CLIFFORD_GRADES = np.array([m.bit_count() for m in (0, 1, 2, 4, 3, 5, 6, 7)])
_REVERSE_SIGN = np.array(
    [1.0 if (int(g) * (int(g) - 1) // 2) % 2 == 0 else -1.0 for g in _CLIFFORD_GRADES]
)
_GRADE_MASKS = {
    k: torch.as_tensor(
        (_CLIFFORD_GRADES == k).astype(np.float64), dtype=torch.float64
    )
    for k in range(4)
}


def _clifford_table_for(ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(_CLIFFORD_TABLE, dtype=ref.dtype, device=ref.device)


def clifford_product(a, b, *, native: Optional[bool] = None) -> torch.Tensor:
    """Geometric product of Cl(3,0) multivectors ``a, b`` (..., 8)."""
    ta, tb = _as_tensor(a), _as_tensor(b)
    if _can_native(native, ta, tb):
        try:
            shape = ta.shape[:-1]
            a_np = _np64(ta).reshape(-1, 8)
            b_np = _np64(tb).reshape(-1, 8)
            out = _native_mv_product(a_np, b_np)
            return _from_np(out.reshape(shape + (8,)), ta)
        except Exception:  # pragma: no cover
            pass
    with mps_safe(ta.device):
        table = _clifford_table_for(ta)
        return torch.einsum("...i,...j,kij->...k", ta, tb, table)


def clifford_reverse(a, *, native: Optional[bool] = None) -> torch.Tensor:
    """Grade-dependent reversal: vectors +, bivectors -, pseudoscalar -."""
    t = _as_tensor(a)
    if _can_native(native, t):
        try:
            shape = t.shape[:-1]
            out = _native_mv_unary(
                "lepaute_clifford_reverse", _np64(t).reshape(-1, 8)
            ).reshape(shape + (8,))
            return _from_np(out, t)
        except Exception:  # pragma: no cover
            pass
    sign = torch.as_tensor(_REVERSE_SIGN, dtype=t.dtype, device=t.device)
    return t * sign


def clifford_grade(a, k: int, *, native: Optional[bool] = None) -> torch.Tensor:
    """Keep only the grade-``k`` part of each multivector."""
    t = _as_tensor(a)
    if _can_native(native, t):
        try:
            shape = t.shape[:-1]
            out = _native_mv_grade(_np64(t).reshape(-1, 8), int(k)).reshape(
                shape + (8,)
            )
            return _from_np(out, t)
        except Exception:  # pragma: no cover
            pass
    mask = torch.as_tensor(
        (_CLIFFORD_GRADES == int(k)).astype(np.float64), dtype=t.dtype, device=t.device
    )
    return t * mask


def clifford_grade_norm(a, k: int, *, native: Optional[bool] = None) -> torch.Tensor:
    """Euclidean norm of the grade-``k`` part of each multivector -> (...)."""
    t = _as_tensor(a)
    if _can_native(native, t):
        try:
            shape = t.shape[:-1]
            out = _native_mv_scalar_fn(
                "lepaute_clifford_grade_norm", _np64(t).reshape(-1, 8), int(k)
            ).reshape(shape)
            return _from_np(out, t)
        except Exception:  # pragma: no cover
            pass
    part = clifford_grade(t, k)
    return part.pow(2).sum(dim=-1).sqrt()


def clifford_pseudoscalar(a, *, native: Optional[bool] = None) -> torch.Tensor:
    """Signed pseudoscalar component ``<a>_3`` (last basis component)."""
    t = _as_tensor(a)
    if _can_native(native, t):
        try:
            shape = t.shape[:-1]
            out = _native_mv_scalar_fn(
                "lepaute_clifford_pseudoscalar", _np64(t).reshape(-1, 8)
            ).reshape(shape)
            return _from_np(out, t)
        except Exception:  # pragma: no cover
            pass
    return t[..., 7]


def clifford_from_vector(v, *, native: Optional[bool] = None) -> torch.Tensor:
    """Embed vectors (..., 3) into multivectors (..., 8) (grade-1 part)."""
    t = _as_tensor(v)
    out = torch.zeros(t.shape[:-1] + (8,), dtype=t.dtype, device=t.device)
    out = out.clone()
    out[..., 1:4] = t
    return out


def clifford_from_scalar(s, *, native: Optional[bool] = None) -> torch.Tensor:
    """Embed scalars (...) into multivectors (..., 8) (grade-0 part)."""
    t = _as_tensor(s)
    out = torch.zeros(t.shape + (8,), dtype=t.dtype, device=t.device)
    out = out.clone()
    out[..., 0] = t
    return out


def clifford_rotate(R, a, *, native: Optional[bool] = None) -> torch.Tensor:
    """Rotate multivectors by ``R a R^{-1}``; ``R`` (3,3) or (B,3,3), ``a`` (...,8).

    Grade-wise action of the rotation on scalars/vectors/bivectors/
    pseudoscalars; this is an algebra homomorphism.
    """
    R_t, t = _as_tensor(R), _as_tensor(a)
    if t.dim() >= 2:
        flat_a = t.reshape(-1, 8)
        n = flat_a.shape[0]
    else:
        flat_a = t.reshape(1, 8)
        n = 1
    if _can_native(native, R_t, t):
        try:
            if R_t.dim() == 2 or R_t.shape[0] == n:
                out = _native_mv_rotate(_np64(R_t), _np64(flat_a))
                out = out.reshape(t.shape[:-1] + (8,))
                return _from_np(out, t)
        except Exception:  # pragma: no cover
            pass
    with mps_safe(t.device):
        # scalar and pseudoscalar are invariant under proper rotations
        scalar = t[..., 0]
        pseudo = t[..., 7]
        v = t[..., 1:4]
        b12, b13, b23 = t[..., 4], t[..., 5], t[..., 6]
        # vector part
        if R_t.dim() == 2:
            v_rot = torch.einsum("ij,...j->...i", R_t, v)
        else:
            v_rot = torch.einsum("...ij,...j->...i", R_t, v)
        # bivector part: B' = R B R^T
        zero = torch.zeros_like(b12)
        B = torch.stack(
            [
                torch.stack([zero, b12, b13], dim=-1),
                torch.stack([-b12, zero, b23], dim=-1),
                torch.stack([-b13, -b23, zero], dim=-1),
            ],
            dim=-2,
        )
        if R_t.dim() == 2:
            B_rot = R_t @ B @ R_t.transpose(-1, -2)
        else:
            B_rot = R_t @ B @ R_t.transpose(-1, -2)
        out = torch.stack(
            [
                scalar,
                v_rot[..., 0],
                v_rot[..., 1],
                v_rot[..., 2],
                B_rot[..., 0, 1],
                B_rot[..., 0, 2],
                B_rot[..., 1, 2],
                pseudo,
            ],
            dim=-1,
        )
    return out


def clifford_pool(a, dim: int = 0, *, native: Optional[bool] = None) -> torch.Tensor:
    """Grade-aware pooling: mean of **every** graded component along ``dim``."""
    t = _as_tensor(a)
    if dim == 0 and t.dim() == 2 and _can_native(native, t):
        try:
            out = _native_mv_pool(_np64(t))
            return _from_np(out, t)
        except Exception:  # pragma: no cover
            pass
    return t.mean(dim=dim)


def clifford_chirality(a, dim: int = 0, *, native: Optional[bool] = None) -> torch.Tensor:
    """Signed mean pseudoscalar along ``dim`` (handedness invariant)."""
    t = _as_tensor(a)
    if dim == 0 and t.dim() == 2 and _can_native(native, t):
        try:
            return _from_np(
                np.asarray(_native_mv_chirality(_np64(t))), t
            ).reshape(())
        except Exception:  # pragma: no cover
            pass
    return clifford_pseudoscalar(t).mean(dim=dim)


def clifford_invariants(a, dim: int = 0) -> torch.Tensor:
    """Rotation invariants: grade norms 0..3 + chirality -> (..., 5)."""
    t = _as_tensor(a)
    pooled = clifford_pool(t, dim=dim)
    chir = clifford_chirality(t, dim=dim)
    parts = [clifford_grade_norm(pooled, k) for k in range(4)]
    parts.append(chir)
    return torch.stack(parts, dim=-1)


# ===========================================================================
# 1. Lie groupoid / algebroid — NumPy object model
# ===========================================================================

_MAX_GROUPOID_OBJECTS = 32


@dataclass
class _GroupoidObject:
    anchor: np.ndarray
    weight: float = 1.0


@dataclass
class _GroupoidArrow:
    src: int
    dst: int
    g: np.ndarray
    admissibility: float = 1.0


def _se3_inverse_np(T: np.ndarray) -> np.ndarray:
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    t = np.asarray(T, dtype=np.float64)[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _as_homogeneous(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape in ((3, 3), (3,)):
        out = np.eye(4, dtype=np.float64)
        if arr.shape == (3, 3):
            out[:3, :3] = arr
        else:
            out[:3, 3] = arr
        return out
    raise ValueError(f"expected a 4x4 homogeneous pose, got shape {arr.shape}")


class LieGroupoid:
    """Partial / local symmetry: a Lie groupoid over a finite object set.

    Mirrors the C object model in ``realgeom.h``: objects carry an SE(3)
    ``anchor`` and a confidence ``weight``, arrows carry a morphism
    ``g : src -> dst`` and an ``admissibility in [0, 1]``.
    """

    MAX_OBJECTS = _MAX_GROUPOID_OBJECTS
    MAX_ARROWS = _MAX_GROUPOID_OBJECTS

    def __init__(self, max_objects: int = _MAX_GROUPOID_OBJECTS):
        self.max_objects = int(max(1, min(int(max_objects), _MAX_GROUPOID_OBJECTS)))
        self.objects: List[_GroupoidObject] = []
        self.arrows: List[_GroupoidArrow] = []

    # -- construction ------------------------------------------------------
    def add_object(self, anchor, weight: float = 1.0) -> int:
        if len(self.objects) >= self.max_objects:
            return -1
        self.objects.append(
            _GroupoidObject(anchor=_as_homogeneous(anchor), weight=float(weight))
        )
        return len(self.objects) - 1

    def add_arrow(self, src: int, dst: int, g, admissibility: float = 1.0) -> int:
        if not (0 <= int(src) < len(self.objects) and 0 <= int(dst) < len(self.objects)):
            return -1
        adm = float(admissibility)
        if not (0.0 <= adm <= 1.0):
            return -1
        if len(self.arrows) >= self.MAX_ARROWS:
            return -1
        if any(a.src == int(src) and a.dst == int(dst) for a in self.arrows):
            return -1
        self.arrows.append(
            _GroupoidArrow(
                src=int(src),
                dst=int(dst),
                g=_as_homogeneous(g),
                admissibility=adm,
            )
        )
        return len(self.arrows) - 1

    # -- partial algebra ---------------------------------------------------
    def identity(self, obj: int) -> np.ndarray:
        if not 0 <= int(obj) < len(self.objects):
            raise IndexError(f"unknown groupoid object {obj}")
        return np.eye(4, dtype=np.float64)

    def inverse(self, i: int):
        if not 0 <= int(i) < len(self.arrows):
            raise IndexError(f"unknown groupoid arrow {i}")
        a = self.arrows[int(i)]
        return _se3_inverse_np(a.g), a.dst, a.src

    def compose(self, i: int, j: int):
        if not (0 <= int(i) < len(self.arrows) and 0 <= int(j) < len(self.arrows)):
            return None
        a, b = self.arrows[int(i)], self.arrows[int(j)]
        if a.dst != b.src:
            return None
        g = a.g @ b.g
        return g, float(a.admissibility * b.admissibility)

    def _find_arrow(self, src: int, dst: int) -> Optional[_GroupoidArrow]:
        for a in self.arrows:
            if a.src == int(src) and a.dst == int(dst):
                return a
        return None

    def act_feature(self, src: int, dst: int, feat):
        if not (0 <= int(src) < len(self.objects) and 0 <= int(dst) < len(self.objects)):
            return None
        arrow = self._find_arrow(src, dst)
        if arrow is None or arrow.admissibility <= 0.0:
            return None
        v = np.asarray(feat, dtype=np.float64).reshape(3)
        R = arrow.g[:3, :3]
        out = R @ v
        weight = float(
            arrow.admissibility
            * self.objects[int(src)].weight
            * self.objects[int(dst)].weight
        )
        return out, weight

    def algebroid_anchor(self, src: int, dst: int, p):
        if not (0 <= int(src) < len(self.objects) and 0 <= int(dst) < len(self.objects)):
            return None
        # Mirror of the C core: anchor_src^-1 * anchor_dst applied to [p; 1].
        T_rel = (
            _se3_inverse_np(self.objects[int(src)].anchor)
            @ self.objects[int(dst)].anchor
        )
        p4 = np.ones(4, dtype=np.float64)
        p4[:3] = np.asarray(p, dtype=np.float64).reshape(3)
        return (T_rel @ p4)[:3]

    # -- symmetry-field statistics ----------------------------------------
    def partial_gain(self) -> float:
        if not self.arrows:
            return 0.0
        return float(np.mean([a.admissibility for a in self.arrows]))

    def global_leak(self) -> float:
        return float(np.clip(1.0 - self.partial_gain(), 0.0, 1.0))

    def __len__(self) -> int:
        return len(self.objects)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"LieGroupoid(objects={len(self.objects)}, "
            f"arrows={len(self.arrows)}, gain={self.partial_gain():.3f})"
        )


def build_groupoid_from_partitions(poses, weights, adjacency) -> LieGroupoid:
    """Build a :class:`LieGroupoid` from per-cell anchors and an adjacency map.

    ``poses``: ``(N, 4, 4)`` object->world anchors.  ``weights``: ``(N,)``
    anchor confidences.  ``adjacency``: ``(N, N)`` numeric matrix of
    admissibilities, or an iterable of ``(src, dst, admissibility)`` triples.
    The arrow ``src -> dst`` is ``inv(A_dst) A_src`` (a src-frame point
    transported into the dst frame).
    """
    poses_arr = np.asarray(poses, dtype=np.float64)
    if poses_arr.ndim == 2:
        poses_arr = poses_arr[None]
    n = poses_arr.shape[0]
    weights_arr = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )
    G = LieGroupoid(max_objects=max(1, n))
    for i in range(n):
        G.add_object(poses_arr[i], weights_arr[i] if i < len(weights_arr) else 1.0)

    pairs: List[Tuple[int, int, float]] = []
    if adjacency is not None:
        if isinstance(adjacency, dict):
            pairs = [(int(i), int(j), float(v)) for (i, j), v in adjacency.items()]
        else:
            adj = np.asarray(adjacency, dtype=np.float64)
            if adj.ndim == 2 and adj.shape == (n, n):
                for i in range(n):
                    for j in range(n):
                        adm = float(np.clip(adj[i, j], 0.0, 1.0))
                        if i != j and adm > 0.0:
                            pairs.append((i, j, adm))
            elif adj.ndim == 2 and adj.shape[1] == 3:
                pairs = [(int(r[0]), int(r[1]), float(r[2])) for r in adj]
            else:
                raise ValueError("unsupported adjacency representation")
    for i, j, adm in pairs:
        if not (0 <= i < n and 0 <= j < n) or i == j:
            continue
        g = _se3_inverse_np(poses_arr[j]) @ poses_arr[i]
        G.add_arrow(i, j, g, float(np.clip(adm, 0.0, 1.0)))
    return G


def gravity_anchor_weight(R, gravity=(0.0, 0.0, -1.0)) -> float:
    """Confidence in the gravity constraint for a rotation, in ``[0, 1]``.

    The object's local ``z`` axis is mapped to the world frame by ``R``; its
    alignment with the (normalised) gravity direction measures how
    informative a gravity prior is for that anchor.
    """
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape == (4, 4):
        arr = arr[:3, :3]
    if arr.shape != (3, 3):
        raise ValueError(f"expected (3,3) or (4,4) rotation, got {arr.shape}")
    g = np.asarray(gravity, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(g)
    if norm < 1e-12:
        return 0.0
    g = g / norm
    obj_z = arr[:, 2]
    w = abs(float(np.dot(g, obj_z)))
    return float(np.clip(w, 0.0, 1.0))


# ===========================================================================
# 3. Flow equivariance (torch)
# ===========================================================================

def _se3_inv_torch(T: torch.Tensor) -> torch.Tensor:
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    R_inv = R.transpose(-1, -2)
    t_inv = -(R_inv @ t.unsqueeze(-1)).squeeze(-1)
    return _build_homogeneous(R_inv, t_inv)


def _se3_exp_torch(xi: torch.Tensor) -> torch.Tensor:
    """SE(3) exponential; batch-first (B, 6) via the shared geometry kernel."""
    return _geometry.se3_exp_map(xi)


def _se3_log_torch(T: torch.Tensor) -> torch.Tensor:
    return _geometry.se3_log_map(T)


def flow_propagate(T0, twist, dt, *, native: Optional[bool] = None) -> torch.Tensor:
    """``T_out = T0 * exp(twist * dt)`` — flow of a left-invariant field."""
    T = _as_tensor(T0)
    tw = _as_tensor(twist).to(dtype=T.dtype, device=T.device)
    single = T.dim() == 2
    if single:
        T = T.unsqueeze(0)
        tw = tw.unsqueeze(0)
    if _can_native(native, T, tw):
        try:
            out = _from_np(_native_flow_propagate(_np64(T), _np64(tw), float(dt)), T)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(T.device):
        step = _se3_exp_torch(tw * float(dt))
        out = torch.bmm(T, step)
    return out.squeeze(0) if single else out


def flow_adjoint_twist(g, twist, *, native: Optional[bool] = None) -> torch.Tensor:
    """Transported generator ``Ad_g twist`` (6x6 SE(3) adjoint)."""
    G = _as_tensor(g)
    tw = _as_tensor(twist).to(dtype=G.dtype, device=G.device)
    single = G.dim() == 2
    if single:
        G = G.unsqueeze(0)
        tw = tw.unsqueeze(0)
    if _can_native(native, G, tw):
        try:
            out = _from_np(_native_flow_adjoint(_np64(tw), _np64(G)), G)
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(G.device):
        Ad = _geometry.se3_adjoint(G)
        out = torch.bmm(Ad, tw.unsqueeze(-1)).squeeze(-1)
    return out.squeeze(0) if single else out


def flow_equivariance_residual(T0, g, twist, dt, *, transport: str = "body",
                               native: Optional[bool] = None) -> torch.Tensor:
    """``|| g * flow(T0, xi, dt) - flow(g * T0, transported_xi, dt) ||_F``.

    ``transport="body"`` (default) is the exact left-action invariance of the
    body-frame flow ``T0 exp(xi dt)``: the body twist is *unchanged* by a left
    group action, so the residual is ``~1e-15`` in float64.
    ``transport="conjugate"`` uses the adjoint transport and the conjugation
    action ``g T g^{-1}``, which is also exact.  ``"spatial"`` evaluates the
    literal spatial-frame formula of ``realgeom.h`` (only ``~0`` for
    left-multiplication flows) and is provided for diagnostics.
    """
    T = _as_tensor(T0)
    G = _as_tensor(g).to(dtype=T.dtype, device=T.device)
    tw = _as_tensor(twist).to(dtype=T.dtype, device=T.device)
    single = T.dim() == 2
    if single:
        T, G, tw = T.unsqueeze(0), G.unsqueeze(0), tw.unsqueeze(0)
    with mps_safe(T.device):
        if transport == "body":
            lhs = torch.bmm(G, flow_propagate(T, tw, dt))
            rhs = flow_propagate(torch.bmm(G, T), tw, dt)
        elif transport in ("conjugate", "adjoint"):
            G_inv = _se3_inv_torch(G)
            lhs = torch.bmm(torch.bmm(G, flow_propagate(T, tw, dt)), G_inv)
            transported = flow_adjoint_twist(G, tw)
            rhs = flow_propagate(torch.bmm(torch.bmm(G, T), G_inv), transported, dt)
        elif transport == "spatial":
            lhs = torch.bmm(G, flow_propagate(T, tw, dt))
            rhs = flow_propagate(torch.bmm(G, T), flow_adjoint_twist(G, tw), dt)
        else:
            raise ValueError(f"unknown flow transport {transport!r}")
        diff = (lhs - rhs).flatten(-2)
        out = diff.pow(2).sum(-1).sqrt()
    return out.squeeze(0) if single else out


def _broadcast_alpha(alpha, batch: int, ref: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(alpha):
        a = alpha.to(dtype=ref.dtype, device=ref.device)
        if a.dim() == 0:
            return a.expand(batch)
        return a.reshape(batch)
    return torch.full(
        (batch,), float(alpha), dtype=ref.dtype, device=ref.device
    )


def flow_equivariant_update(
    T0, twist, dt, T_obs, alpha, *, native: Optional[bool] = None
) -> torch.Tensor:
    """Gated fusion ``T_pred * exp(alpha * log(T_pred^-1 T_obs))``.

    ``alpha = 0`` recovers the pure flow prediction, ``alpha = 1`` the
    observation exactly.
    """
    T = _as_tensor(T0)
    tw = _as_tensor(twist).to(dtype=T.dtype, device=T.device)
    obs = _as_tensor(T_obs).to(dtype=T.dtype, device=T.device)
    single = T.dim() == 2
    if single:
        T, tw, obs = T.unsqueeze(0), tw.unsqueeze(0), obs.unsqueeze(0)
    a = _broadcast_alpha(alpha, T.shape[0], T)
    if _can_native(native, T, tw, obs):
        try:
            out = _from_np(
                _native_flow_update(
                    _np64(T), _np64(tw), float(dt), _np64(obs), _np64(a)
                ),
                T,
            )
            return out.squeeze(0) if single else out
        except Exception:  # pragma: no cover
            pass
    with mps_safe(T.device):
        pred = flow_propagate(T, tw, dt)
        rel = torch.bmm(_se3_inv_torch(pred), obs)
        xi_rel = _se3_log_torch(rel)
        out = torch.bmm(pred, _se3_exp_torch(xi_rel * a.unsqueeze(-1)))
    return out.squeeze(0) if single else out


def flow_trajectory(T0, twist, ts, *, native: Optional[bool] = None) -> torch.Tensor:
    """Constant-twist trajectory ``T(t) = T0 exp(twist * t)`` -> (B, N, 4, 4)."""
    T = _as_tensor(T0)
    tw = _as_tensor(twist).to(dtype=T.dtype, device=T.device)
    single = T.dim() == 2
    if single:
        T = T.unsqueeze(0)
        tw = tw.unsqueeze(0)
    ts_t = _as_tensor(ts).reshape(-1).to(dtype=T.dtype, device=T.device)
    B, N = T.shape[0], ts_t.shape[0]
    with mps_safe(T.device):
        xi_all = tw.unsqueeze(1) * ts_t.reshape(1, N, 1)  # (B,N,6)
        steps = _se3_exp_torch(xi_all.reshape(B * N, 6)).reshape(B, N, 4, 4)
        out = torch.matmul(T.unsqueeze(1), steps)
    return out.squeeze(0) if single else out


# ===========================================================================
# 2. Tunable soft equivariance
# ===========================================================================

def soft_equivariance_blend(raw, equivariant, alpha, *, native: Optional[bool] = None):
    """``out = (1 - alpha) * raw + alpha * equivariant`` (NumPy/torch, broadcast).

    ``alpha = 1`` is strict equivariance, ``alpha = 0`` switches it off.
    """
    # Native kernel only makes sense for a scalar gate; keep tensor gates in
    # torch so autograd and broadcasting survive untouched.
    alpha_scalar: Optional[float] = None
    if torch.is_tensor(alpha):
        if alpha.numel() == 1:
            alpha_scalar = float(alpha.detach())
    else:
        try:
            alpha_scalar = float(alpha)
        except (TypeError, ValueError):
            alpha_scalar = None

    if torch.is_tensor(raw) or torch.is_tensor(equivariant):
        r = _as_tensor(raw)
        e = _as_tensor(equivariant).to(dtype=r.dtype, device=r.device)
        if alpha_scalar is not None and _can_native(native, r, e):
            try:
                n = int(r.numel())
                if e.numel() == n and n <= 4_000_000:
                    flat_r = _np64(r).reshape(-1)
                    flat_e = _np64(e).reshape(-1)
                    out = np.empty(n, dtype=np.float64)
                    _C_LIB.lepaute_soft_equivariance_blend(
                        flat_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        flat_e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        n,
                        alpha_scalar,
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                    return _from_np(out.reshape(tuple(r.shape)), r)
            except Exception:  # pragma: no cover
                pass
        return (1.0 - alpha) * r + alpha * e

    raw_is_float = np.asarray(raw).dtype.kind == "f"
    cmp_dtype = np.asarray(raw).dtype if raw_is_float else np.float64
    r = np.asarray(raw, dtype=cmp_dtype)
    e = np.asarray(equivariant, dtype=cmp_dtype)
    if alpha_scalar is not None and _can_native(native):
        try:
            n = int(r.size)
            if e.size == n:
                out = np.empty(n, dtype=np.float64)
                _C_LIB.lepaute_soft_equivariance_blend(
                    np.ascontiguousarray(r, dtype=np.float64).ravel().ctypes.data_as(
                        ctypes.POINTER(ctypes.c_double)
                    ),
                    np.ascontiguousarray(e, dtype=np.float64).ravel().ctypes.data_as(
                        ctypes.POINTER(ctypes.c_double)
                    ),
                    n,
                    alpha_scalar,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                return out.reshape(r.shape)
        except Exception:  # pragma: no cover
            pass
    if alpha_scalar is None:
        return (1.0 - alpha) * r + alpha * e
    return (1.0 - alpha_scalar) * r + alpha_scalar * e


def soft_equivariance_bound(alpha: float, b: float, lipschitz: float) -> float:
    """Proven error bound ``|alpha| * b * L`` of the relaxed operator."""
    if _can_native(None):
        try:
            return float(_C_LIB.lepaute_soft_equivariance_bound(float(alpha), float(b), float(lipschitz)))
        except Exception:  # pragma: no cover
            pass
    return float(abs(float(alpha)) * float(b) * float(lipschitz))


def _commutation_matrix(generator: np.ndarray) -> np.ndarray:
    n = generator.shape[0]
    I = np.eye(n, dtype=np.float64)
    return np.kron(I, generator) - np.kron(generator.T, I)


def project_weights_onto_equivariant_subspace(
    W, generators, threshold: float = 0.0
):
    """Orthogonal projection of ``W`` onto the (truncated) commutant.

    The commutation constraints ``W G = G W`` are vectorised with
    ``M = I (x) G - G^T (x) I``; the projection keeps the right-singular
    directions of ``M`` whose singular value is ``<= threshold`` (so
    ``threshold = 0`` is the exact commutant).

    Returns ``(W_proj, relative_residual)``.
    """
    is_torch = torch.is_tensor(W)
    if is_torch:
        arr = W.detach().cpu().numpy().astype(np.float64)
        ref = W
    else:
        arr = np.asarray(W, dtype=np.float64)
        ref = None
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"expected a square W (n,n), got {arr.shape}")
    n = arr.shape[0]

    gen_list: List[np.ndarray] = []
    if torch.is_tensor(generators):
        gens = [generators.detach().cpu().numpy().astype(np.float64)]
    elif isinstance(generators, (list, tuple)):
        gens = [
            g.detach().cpu().numpy().astype(np.float64)
            if torch.is_tensor(g)
            else np.asarray(g, dtype=np.float64)
            for g in generators
        ]
    else:
        gens = [np.asarray(generators, dtype=np.float64)]
    for g in gens:
        g = np.asarray(g, dtype=np.float64)
        if g.shape != (n, n):
            raise ValueError(f"generator must be ({n},{n}), got {g.shape}")
        gen_list.append(g)

    Ms = np.concatenate([_commutation_matrix(g) for g in gen_list], axis=0)
    U, sigma, Vt = np.linalg.svd(Ms, full_matrices=True)
    sigma_max = float(sigma.max()) if sigma.size else 0.0
    # Truncation threshold ``b``: keep eigen-directions with |lambda| < b^2
    # (``b = 0`` keeps the exact kernel) plus a small 1e-12 relative floor.
    floor = 1e-12 * sigma_max if sigma_max > 0.0 else 1e-12
    tol = max(float(threshold) ** 2, floor)
    keep = sigma <= tol
    if not np.any(keep):
        # Numerical safety: always retain at least the most symmetric direction.
        keep = np.zeros_like(sigma, dtype=bool)
        keep[int(np.argmin(sigma))] = True
    basis = Vt[keep]  # (r, n^2)
    vec = arr.reshape(-1)
    coeff = basis @ vec
    proj_vec = basis.T @ coeff
    proj = proj_vec.reshape(n, n)
    resid = float(np.linalg.norm(vec - proj_vec) / (np.linalg.norm(vec) + 1e-12))

    if is_torch:
        return (
            torch.as_tensor(proj, dtype=ref.dtype, device=ref.device),
            resid,
        )
    return proj, resid


def _apply_transform_line(t, v):
    if callable(t):
        return t(v)
    if torch.is_tensor(t) or torch.is_tensor(v):
        vt = _as_tensor(v)
        tt = _as_tensor(t)
        if vt.shape[-1] != tt.shape[-1]:
            raise ValueError(
                "array transforms must act on the last (vector) dimension"
            )
        return torch.einsum("ij,...j->...i", tt, vt)
    va = np.asarray(v, dtype=np.float64)
    ta = np.asarray(t, dtype=np.float64)
    if va.shape[-1] != ta.shape[-1]:
        raise ValueError("array transforms must act on the last (vector) dimension")
    return np.einsum("ij,...j->...i", ta, va)


def measure_equivariance_error(fn, x, transform_in, transform_out) -> float:
    """Relative equivariance error ``||T_out f(x) - f(T_in x)|| / ||T_out f(x)||``."""
    y = fn(x)
    x_in = _apply_transform_line(transform_in, x)
    y_transformed = fn(x_in)
    y_out = _apply_transform_line(transform_out, y)

    if torch.is_tensor(y_out) or torch.is_tensor(y_transformed):
        a = _as_tensor(y_out).detach().double()
        b = _as_tensor(y_transformed).detach().double()
        num = torch.linalg.norm((a - b).reshape(-1))
        den = torch.linalg.norm(a.reshape(-1)) + 1e-12
        return float(num / den)
    a = np.asarray(y_out, dtype=np.float64)
    b = np.asarray(y_transformed, dtype=np.float64)
    num = float(np.linalg.norm(a.ravel() - b.ravel()))
    den = float(np.linalg.norm(a.ravel()) + 1e-12)
    return float(num / den)


# ===========================================================================
# 5. Sim(3)-consistent synthetic training data
# ===========================================================================

def _cfg_get(config, name: str, default):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _intrinsics_from_config(config):
    h = int(_cfg_get(config, "orig_h", 64))
    w = int(_cfg_get(config, "orig_w", 64))
    fx = float(_cfg_get(config, "fx", 50.0))
    fy = float(_cfg_get(config, "fy", 50.0))
    cx = float(_cfg_get(config, "cx", 0.5 * w))
    cy = float(_cfg_get(config, "cy", 0.5 * h))
    K = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return K, h, w


def planar_homography(K, R, t, log_scale: float, Z0: float) -> np.ndarray:
    """Exact planar retargeting homography ``H = K (sR + t n^T / Z0) K^-1``.

    ``n = (0, 0, 1)`` is the plane normal and ``Z0`` the object scale prior
    (the plane depth).  ``log_scale`` is ``log s``.
    """
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    s = float(np.exp(float(log_scale)))
    Z0 = float(Z0)
    if abs(Z0) < 1e-9:
        Z0 = 1e-9
    A = s * R + np.outer(t, np.array([0.0, 0.0, 1.0], dtype=np.float64)) / Z0
    return K @ A @ np.linalg.inv(K)


def _axis_angle_rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3)
    axis = axis / norm
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


class Sim3SyntheticDataset(torch.utils.data.Dataset):
    """Flow6D-style Sim(3)-consistent synthetic image pairs (no real labels).

    Each sample is generated deterministically from ``(seed, index)``: a
    synthetic textured image ``t_a`` is retargeted with the *exact* planar
    homography ``H = K (sR + t n^T / Z0) K^-1`` (``n = (0,0,1)``), and the
    ground-truth Sim(3) pose ``sim3_gt = [[sR, t], [0, 1]]`` is returned for
    the consistency losses.  ``__getitem__`` returns the dict specified by the
    contract: ``t_a, t_b, xi_gt, xi_noisy, obj_idx, scale_prior,
    log_scale_gt, sim3_gt``.
    """

    def __init__(
        self,
        config,
        length: int = 64,
        seed: int = 0,
        scale_range: Tuple[float, float] = (0.8, 1.25),
        max_rot_deg: float = 15.0,
        max_trans: float = 0.3,
    ):
        self.config = config
        self.length = int(length)
        self.seed = int(seed)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.max_rot_deg = float(max_rot_deg)
        self.max_trans = float(max_trans)

        self.K, self.height, self.width = _intrinsics_from_config(config)
        self.object_names = list(_cfg_get(config, "object_names", []) or [])
        object_scales = _cfg_get(config, "object_scales", {}) or {}
        self.object_scales = list(object_scales.values()) if object_scales else []

    def __len__(self) -> int:
        return self.length

    def _rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng(self.seed * 100003 + int(idx))

    def _texture(self, idx: int, rng: np.random.Generator) -> np.ndarray:
        import cv2

        H, W = self.height, self.width
        small_h = max(4, H // 16)
        small_w = max(4, W // 16)
        low = rng.random((small_h, small_w, 3)).astype(np.float32)
        tex = cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)
        noise = rng.random((H, W, 3)).astype(np.float32)
        img = np.clip(0.65 * tex + 0.35 * noise, 0.0, 1.0)
        return img.astype(np.float32)

    def _warp(self, img: np.ndarray, Hmat: np.ndarray) -> np.ndarray:
        import cv2

        H, W = self.height, self.width
        out = cv2.warpPerspective(
            img,
            np.asarray(Hmat, dtype=np.float64),
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return out.astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        idx = int(idx) % max(self.length, 1)
        rng = self._rng(idx)
        H, W = self.height, self.width

        # -- object identity / scale prior ---------------------------------
        if self.object_scales:
            obj_idx = int(rng.integers(0, len(self.object_scales)))
            scale_prior = float(self.object_scales[obj_idx])
        else:
            obj_idx = int(rng.integers(0, max(len(self.object_names), 1)))
            scale_prior = float(rng.uniform(0.25, 0.6))

        # -- Sim(3) ground truth -------------------------------------------
        axis = rng.normal(size=3)
        angle = float(rng.uniform(0.0, math.radians(self.max_rot_deg)))
        R = _axis_angle_rotation(axis, angle)
        t = rng.uniform(-self.max_trans, self.max_trans, size=3)
        lo, hi = self.scale_range
        scale = float(rng.uniform(lo, hi))
        log_scale_gt = float(math.log(scale))

        sim3_gt = np.eye(4, dtype=np.float64)
        sim3_gt[:3, :3] = scale * R
        sim3_gt[:3, 3] = t

        # -- exact planar homography pair ----------------------------------
        Hmat = planar_homography(self.K, R, t, log_scale_gt, scale_prior)
        img_a = self._texture(idx, rng)
        img_b = self._warp(img_a, Hmat)

        # -- SE(3) tangents -------------------------------------------------
        T_se3 = np.eye(4, dtype=np.float64)
        T_se3[:3, :3] = R
        T_se3[:3, 3] = t
        xi_gt = _geometry.se3_log_map(
            torch.from_numpy(T_se3).unsqueeze(0)
        )[0].numpy().astype(np.float32)
        noise = rng.normal(0.0, 0.01, size=6).astype(np.float32)
        xi_noisy = (xi_gt + noise).astype(np.float32)

        return {
            "t_a": torch.from_numpy(np.ascontiguousarray(img_a.transpose(2, 0, 1))),
            "t_b": torch.from_numpy(np.ascontiguousarray(img_b.transpose(2, 0, 1))),
            "xi_gt": torch.from_numpy(xi_gt),
            "xi_noisy": torch.from_numpy(xi_noisy),
            "obj_idx": int(obj_idx),
            "scale_prior": float(scale_prior),
            "log_scale_gt": float(log_scale_gt),
            "sim3_gt": torch.from_numpy(sim3_gt.astype(np.float32)),
        }


# -- Flow6D-style consistency losses ----------------------------------------

def _batch_sim3_pose(x, ref: Optional[torch.Tensor] = None) -> torch.Tensor:
    t = _as_tensor(x)
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if ref is not None:
        t = t.to(dtype=ref.dtype, device=ref.device)
    return t


def sim3_closure_loss(S_a, S_b, S_ab) -> torch.Tensor:
    """Composition consistency: ``mean ||S_ab - S_a S_b||-style residual``."""
    a = _batch_sim3_pose(S_a)
    b = _batch_sim3_pose(S_b, a)
    ab = _batch_sim3_pose(S_ab, a)
    res = sim3_consistency_residual(a, b, ab, native=False)
    return res.max(dim=-1).values.mean()


def sim3_inverse_loss(S_ab, S_ba) -> torch.Tensor:
    """Inverse consistency: ``mean ||S_ab S_ba - I||_F / 4``."""
    ab = _batch_sim3_pose(S_ab)
    ba = _batch_sim3_pose(S_ba, ab)
    prod = sim3_mul(ab, ba, native=False)
    eye4 = _eye_like(ab, 4).expand_as(ab)
    return (_safe_fro_norm(prod - eye4) / 4.0).mean()


def sim3_continuity_loss(S_t, S_next, S_rel) -> torch.Tensor:
    """Temporal continuity: ``mean ||S_next - S_t S_rel||_F / 4``."""
    st = _batch_sim3_pose(S_t)
    sn = _batch_sim3_pose(S_next, st)
    sr = _batch_sim3_pose(S_rel, st)
    pred = sim3_mul(st, sr, native=False)
    return (_safe_fro_norm(sn - pred) / 4.0).mean()


def sim3_consistency_loss(
    S_a,
    S_b,
    S_ab,
    S_ba=None,
    S_t=None,
    S_next=None,
    S_rel=None,
    closure_weight: float = 1.0,
    inverse_weight: float = 0.5,
    continuity_weight: float = 0.1,
) -> torch.Tensor:
    """Weighted Flow6D consistency loss (only complete triples contribute)."""
    terms = []
    weights = []
    if S_a is not None and S_b is not None and S_ab is not None:
        terms.append(sim3_closure_loss(S_a, S_b, S_ab))
        weights.append(float(closure_weight))
    if S_ab is not None and S_ba is not None:
        terms.append(sim3_inverse_loss(S_ab, S_ba))
        weights.append(float(inverse_weight))
    if S_t is not None and S_next is not None and S_rel is not None:
        terms.append(sim3_continuity_loss(S_t, S_next, S_rel))
        weights.append(float(continuity_weight))
    if not terms:
        base = _as_tensor(S_a if S_a is not None else np.zeros(1))
        return torch.zeros((), dtype=base.dtype, device=base.device)
    out = terms[0] * weights[0]
    for term, w in zip(terms[1:], weights[1:]):
        out = out + term * w
    return out


# ===========================================================================
# 6b. Equivariance-aware structured pruning
# ===========================================================================

def count_parameters(model: nn.Module) -> int:
    """Total number of scalar parameters of ``model``."""
    return int(sum(p.numel() for p in model.parameters()))


_CHANNEL_SAFE_TYPES = (
    nn.ReLU,
    nn.LeakyReLU,
    nn.GELU,
    nn.SiLU,
    nn.Tanh,
    nn.Identity,
    nn.Dropout,
    nn.MaxPool2d,
    nn.AvgPool2d,
    nn.AdaptiveAvgPool2d,
    nn.Flatten,
)


def _siblings(model: nn.Module, parent_name: str):
    parent = model.get_submodule(parent_name) if parent_name else model
    return list(parent.named_children())


def _full_name(parent_name: str, child_name: str) -> str:
    return f"{parent_name}.{child_name}" if parent_name else child_name


def _match_consumer(mod: nn.Module, full_name: str, channels: int):
    """Return ``(kind, full_name)`` when ``mod`` consumes ``channels`` features."""
    if isinstance(mod, nn.Conv2d):
        if mod.groups == 1 and mod.in_channels == channels:
            return "conv", full_name
        return None
    if isinstance(mod, nn.Linear):
        if mod.in_features == channels:
            return "linear", full_name
        return None
    if isinstance(mod, nn.Sequential):
        for child_name, child in mod.named_children():
            child_full = f"{full_name}.{child_name}"
            if isinstance(child, _CHANNEL_SAFE_TYPES):
                continue
            return _match_consumer(child, child_full, channels)
    return None


def equivariant_channel_groups(model: nn.Module, group_size: int = 4) -> List[dict]:
    """Discover ``Conv2d -> BatchNorm2d -> Conv2d/Linear`` pruneable chains.

    Whole channel groups of ``group_size`` are the pruning unit so the Lie
    action stays block structured (equivariance preserved exactly).
    """
    chains: List[dict] = []
    group_size = max(1, int(group_size))
    for parent_name, parent in model.named_modules():
        siblings = list(parent.named_children())
        for idx, (conv_name, conv) in enumerate(siblings):
            if not isinstance(conv, nn.Conv2d):
                continue
            if conv.groups != 1:
                continue
            if idx + 1 >= len(siblings):
                continue
            bn_name, bn = siblings[idx + 1]
            if not isinstance(bn, nn.BatchNorm2d):
                continue
            if bn.num_features != conv.out_channels:
                continue
            # skip activations / pooling to find the consumer of these channels
            next_kind = None
            next_name = None
            for j in range(idx + 2, len(siblings)):
                name_j, mod_j = siblings[j]
                if isinstance(mod_j, nn.Conv2d):
                    if mod_j.groups != 1 or mod_j.in_channels != conv.out_channels:
                        break
                    next_kind, next_name = "conv", _full_name(parent_name, name_j)
                    break
                if isinstance(mod_j, nn.Linear):
                    if mod_j.in_features != conv.out_channels:
                        break
                    next_kind, next_name = "linear", _full_name(parent_name, name_j)
                    break
                if isinstance(mod_j, _CHANNEL_SAFE_TYPES):
                    continue
                break
            if next_kind is None and parent_name:
                # The consumer may live right after the enclosing container
                # (e.g. ``Sequential(features) -> Linear head``).  Climb one
                # level and keep scanning channel-safe siblings only.
                container_name, _, leaf = parent_name.rpartition(".")
                container = (
                    model.get_submodule(container_name) if container_name else model
                )
                grand = list(container.named_children())
                pos = next(
                    (k for k, (nm, _) in enumerate(grand) if nm == leaf), None
                )
                if pos is not None:
                    for k in range(pos + 1, len(grand)):
                        nm, mod = grand[k]
                        if isinstance(mod, _CHANNEL_SAFE_TYPES):
                            continue
                        match = _match_consumer(
                            mod, _full_name(container_name, nm), conv.out_channels
                        )
                        if match is not None:
                            next_kind, next_name = match
                        break
            if next_kind is None:
                continue
            chains.append(
                {
                    "conv": _full_name(parent_name, conv_name),
                    "bn": _full_name(parent_name, bn_name),
                    "next": next_name,
                    "next_kind": next_kind,
                    "channels": int(conv.out_channels),
                    "group_size": group_size,
                }
            )
    return chains


def _set_submodule(model: nn.Module, name: str, new_module: nn.Module) -> None:
    parent_name, _, child_name = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child_name, new_module)


def _importances(bn: nn.BatchNorm2d) -> torch.Tensor:
    if bn.weight is not None:
        return bn.weight.detach().abs().to(torch.float64)
    if bn.running_var is not None:
        return bn.running_var.detach().to(torch.float64).sqrt()
    return torch.ones(bn.num_features, dtype=torch.float64)


def _channel_keep_mask(
    importance: torch.Tensor, n_groups: int, group_size: int, target_ratio: float
) -> np.ndarray:
    """Group-level keep mask (native pruning kernel first)."""
    group_imp = (
        importance.float().reshape(n_groups, group_size).mean(dim=1).double()
    )
    if HAS_C_REALGEOM and _C_LIB is not None:
        try:
            mask, _ = _native_prune_mask(
                group_imp.numpy(), n_groups, group_size, float(target_ratio)
            )
            if mask.shape[0] == n_groups:
                return mask
        except Exception:  # pragma: no cover
            pass
    keep_n = int(math.ceil((1.0 - float(target_ratio)) * n_groups))
    keep_n = max(1, min(keep_n, n_groups))
    order = torch.argsort(group_imp, descending=True)
    mask = np.zeros(n_groups, dtype=bool)
    mask[order[:keep_n].numpy()] = True
    return mask


def _slice_conv_out(conv: nn.Conv2d, keep: torch.Tensor) -> nn.Conv2d:
    new = nn.Conv2d(
        conv.in_channels,
        int(keep.numel()),
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        new.weight.copy_(conv.weight[keep])
        if conv.bias is not None:
            new.bias.copy_(conv.bias[keep])
    return new


def _slice_conv_in(conv: nn.Conv2d, keep: torch.Tensor) -> nn.Conv2d:
    new = nn.Conv2d(
        int(keep.numel()),
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        new.weight.copy_(conv.weight[:, keep])
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def _slice_bn(bn: nn.BatchNorm2d, keep: torch.Tensor) -> nn.BatchNorm2d:
    new = nn.BatchNorm2d(
        int(keep.numel()),
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
        device=bn.weight.device if bn.weight is not None else None,
        dtype=bn.weight.dtype if bn.weight is not None else None,
    )
    with torch.no_grad():
        if bn.weight is not None:
            new.weight.copy_(bn.weight[keep])
            new.bias.copy_(bn.bias[keep])
        if bn.running_mean is not None:
            new.running_mean.copy_(bn.running_mean[keep])
            new.running_var.copy_(bn.running_var[keep])
    return new


def _slice_linear_in(lin: nn.Linear, keep: torch.Tensor) -> nn.Linear:
    new = nn.Linear(
        int(keep.numel()),
        lin.out_features,
        bias=lin.bias is not None,
        device=lin.weight.device,
        dtype=lin.weight.dtype,
    )
    with torch.no_grad():
        new.weight.copy_(lin.weight[:, keep])
        if lin.bias is not None:
            new.bias.copy_(lin.bias)
    return new


def structured_prune_equivariant(
    model: nn.Module, target_ratio: float, group_size: int = 4
) -> dict:
    """Prune whole channel groups of ``Conv->BN->Conv/Linear`` chains.

    Returns ``{"total_params", "pruned_params", "reduction", "groups_kept",
    "groups_pruned"}``; the model output shape is preserved.
    """
    total_before = count_parameters(model)
    target_ratio = float(max(0.0, min(target_ratio, 1.0)))
    group_size = max(1, int(group_size))
    chains = equivariant_channel_groups(model, group_size)

    groups_kept = 0
    groups_pruned = 0

    for chain in chains:
        try:
            conv = model.get_submodule(chain["conv"])
            bn = model.get_submodule(chain["bn"])
            nxt = model.get_submodule(chain["next"])
        except AttributeError:
            continue
        channels = int(conv.out_channels)
        n_groups = channels // group_size
        if n_groups < 1 or channels % group_size != 0:
            continue
        if bn.num_features != channels:
            continue
        if target_ratio <= 0.0:
            groups_kept += n_groups
            continue

        importance = _importances(bn)
        keep_groups = _channel_keep_mask(
            importance, n_groups, group_size, target_ratio
        )
        kept_group_count = int(keep_groups.sum())
        groups_kept += kept_group_count
        groups_pruned += int(n_groups - kept_group_count)
        if kept_group_count >= n_groups or kept_group_count == 0:
            continue
        keep_channels = (
            torch.arange(channels)[
                torch.as_tensor(
                    np.repeat(keep_groups, group_size)[:channels], dtype=torch.bool
                )
            ]
        )
        keep_channels = keep_channels.to(conv.weight.device)

        _set_submodule(model, chain["conv"], _slice_conv_out(conv, keep_channels))
        _set_submodule(model, chain["bn"], _slice_bn(bn, keep_channels))
        if chain["next_kind"] == "conv":
            _set_submodule(
                model, chain["next"], _slice_conv_in(nxt, keep_channels)
            )
        else:
            _set_submodule(
                model, chain["next"], _slice_linear_in(nxt, keep_channels)
            )

    total_after = count_parameters(model)
    pruned = int(total_before - total_after)
    return {
        "total_params": int(total_before),
        "pruned_params": pruned,
        "reduction": float(pruned / total_before) if total_before else 0.0,
        "groups_kept": int(groups_kept),
        "groups_pruned": int(groups_pruned),
    }
