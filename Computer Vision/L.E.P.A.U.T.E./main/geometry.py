import os
import ctypes
import platform
import numpy as np
import torch
from globals import mps_safe, logger

def _load_c_library():
    system = platform.system()
    if system == "Darwin":
        ext = ".dylib"
    elif system == "Windows":
        ext = ".dll"
    else:
        ext = ".so"

    this_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(this_dir, "..", "core", "build", f"liblepaute_core{ext}"),
        os.path.join(this_dir, "..", "core", f"liblepaute_core{ext}"),
        os.path.join(this_dir, f"liblepaute_core{ext}"),
        f"liblepaute_core{ext}",
    ]

    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            try:
                lib = ctypes.CDLL(abs_path)
                logger.info(f"[Geometry C-Core] Loaded: {abs_path}")
                return lib
            except Exception as e:
                logger.warning(f"[Geometry C-Core] Failed to load {abs_path}: {e}")

    logger.warning("[Geometry C-Core] Native library not found – using pure PyTorch fallback")
    return None

_c_lib = _load_c_library()

class LePauteSe3(ctypes.Structure):
    _fields_ = [("data", ctypes.c_double * 16)]

class LePauteTangent(ctypes.Structure):
    _fields_ = [("data", ctypes.c_double * 6)]

class LePauteIntrinsics(ctypes.Structure):
    _fields_ = [
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
    ]

class LePauteGnConfig(ctypes.Structure):
    _fields_ = [
        ("num_levels", ctypes.c_int),
        ("max_iters_per_level", ctypes.c_int),
        ("huber_delta", ctypes.c_double),
        ("use_robust_loss", ctypes.c_int),
        ("initial_lm_lambda", ctypes.c_double),
        ("min_grad_thresh", ctypes.c_double),
    ]

# ---------------------------------------------------------------------------
# Real-geometry layer bindings (core/include/realgeom.h).
#
# Declared here next to the SE(3) structures, but bound in an isolated
# try/except further below so that the pre-existing `_HAS_OPTIMIZATION` /
# `_c_lib` behaviour is completely untouched when the loaded native library
# predates the real-geometry layer.  In that case `_HAS_REALGEOM` stays False and
# `main/real_geometry.py` transparently runs its Python fallbacks.
# ---------------------------------------------------------------------------

class LePauteSim3(ctypes.Structure):
    _fields_ = [("data", ctypes.c_double * 16)]

class LePauteSim3Tangent(ctypes.Structure):
    _fields_ = [("data", ctypes.c_double * 7)]

class LePauteMultivector(ctypes.Structure):
    _fields_ = [("data", ctypes.c_double * 8)]

class LePauteLieBnState(ctypes.Structure):
    _fields_ = [
        ("mean", ctypes.c_double * 9),
        ("var", ctypes.c_double * 3),
        ("momentum", ctypes.c_double),
        ("count", ctypes.c_int),
        ("initialized", ctypes.c_int),
    ]

LEPAUTE_MAX_GROUPOID_OBJECTS = 32

class LePauteGroupoidObject(ctypes.Structure):
    _fields_ = [
        ("anchor", LePauteSe3),
        ("weight", ctypes.c_double),
    ]

class LePauteGroupoidArrow(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_int),
        ("dst", ctypes.c_int),
        ("g", LePauteSe3),
        ("admissibility", ctypes.c_double),
    ]

class LePauteGroupoid(ctypes.Structure):
    _fields_ = [
        ("n_objects", ctypes.c_int),
        ("objects", LePauteGroupoidObject * LEPAUTE_MAX_GROUPOID_OBJECTS),
        ("n_arrows", ctypes.c_int),
        ("arrows", LePauteGroupoidArrow * LEPAUTE_MAX_GROUPOID_OBJECTS),
    ]

if _c_lib is not None:
    try:
        _c_lib.lepaute_skew_symmetric.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _c_lib.lepaute_skew_symmetric.restype = None

        _c_lib.lepaute_se3_exp.argtypes = [
            ctypes.POINTER(LePauteTangent),
            ctypes.POINTER(LePauteSe3),
        ]
        _c_lib.lepaute_se3_exp.restype = None

        _c_lib.lepaute_se3_log.argtypes = [
            ctypes.POINTER(LePauteSe3),
            ctypes.POINTER(LePauteTangent),
        ]
        _c_lib.lepaute_se3_log.restype = None

        _c_lib.lepaute_se3_adjoint.argtypes = [
            ctypes.POINTER(LePauteSe3),
            ctypes.POINTER(ctypes.c_double),
        ]
        _c_lib.lepaute_se3_adjoint.restype = None

        _c_lib.lepaute_so3_left_jacobian.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _c_lib.lepaute_so3_left_jacobian.restype = None

        _c_lib.lepaute_so3_left_jacobian_inv.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _c_lib.lepaute_so3_left_jacobian_inv.restype = None

        _c_lib.lepaute_lm_refine_pose_pyramid.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(LePauteIntrinsics),
            ctypes.POINTER(LePauteGnConfig),
            ctypes.POINTER(LePauteSe3),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _c_lib.lepaute_lm_refine_pose_pyramid.restype = ctypes.c_double

        _HAS_OPTIMIZATION = True
        logger.info("[Geometry C-Core] Photometric LM optimization symbols loaded")
    except AttributeError as e:
        logger.warning(f"[Geometry C-Core] Missing symbols, partial fallback: {e}")
        _HAS_OPTIMIZATION = False
else:
    _HAS_OPTIMIZATION = False


def _bind_real_geometry(lib):
    """Bind the real-geometry math kernels (see realgeom.h).

    Raises ``AttributeError`` when one of the symbols is missing so the caller
    can keep the pure-Python fallback path of ``main/real_geometry.py``.
    """
    # -- shared SE(3) helpers used by the Sim(3) / flow bridges --------------
    lib.lepaute_se3_identity.argtypes = [ctypes.POINTER(LePauteSe3)]
    lib.lepaute_se3_identity.restype = None
    lib.lepaute_se3_mul.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(LePauteSe3),
    ]
    lib.lepaute_se3_mul.restype = None
    lib.lepaute_se3_inv.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(LePauteSe3),
    ]
    lib.lepaute_se3_inv.restype = None

    # -- 5. Sim(3) ----------------------------------------------------------
    lib.lepaute_sim3_identity.argtypes = [ctypes.POINTER(LePauteSim3)]
    lib.lepaute_sim3_identity.restype = None
    lib.lepaute_sim3_mul.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3),
    ]
    lib.lepaute_sim3_mul.restype = None
    lib.lepaute_sim3_inv.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3),
    ]
    lib.lepaute_sim3_inv.restype = None
    lib.lepaute_sim3_exp.argtypes = [
        ctypes.POINTER(LePauteSim3Tangent),
        ctypes.POINTER(LePauteSim3),
    ]
    lib.lepaute_sim3_exp.restype = None
    lib.lepaute_sim3_log.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3Tangent),
    ]
    lib.lepaute_sim3_log.restype = None
    lib.lepaute_sim3_adjoint.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_sim3_adjoint.restype = None
    lib.lepaute_sim3_scale.argtypes = [ctypes.POINTER(LePauteSim3)]
    lib.lepaute_sim3_scale.restype = ctypes.c_double
    lib.lepaute_sim3_from_se3.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.c_double,
        ctypes.POINTER(LePauteSim3),
    ]
    lib.lepaute_sim3_from_se3.restype = None
    lib.lepaute_sim3_to_se3.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_sim3_to_se3.restype = None
    lib.lepaute_sim3_consistency_residual.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_sim3_consistency_residual.restype = ctypes.c_double
    lib.lepaute_sim3_relative_scale.argtypes = [
        ctypes.POINTER(LePauteSim3),
        ctypes.POINTER(LePauteSim3),
    ]
    lib.lepaute_sim3_relative_scale.restype = ctypes.c_double

    # -- SO(3) matrix helpers ----------------------------------------------
    lib.lepaute_so3_exp_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_so3_exp_matrix.restype = None
    lib.lepaute_so3_log_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_so3_log_matrix.restype = None
    lib.lepaute_so3_mean.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_so3_mean.restype = ctypes.c_int
    lib.lepaute_so3_geodesic_distance.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_so3_geodesic_distance.restype = ctypes.c_double

    # -- 6a. LieBN ----------------------------------------------------------
    lib.lepaute_liebn_init.argtypes = [
        ctypes.POINTER(LePauteLieBnState),
        ctypes.c_double,
    ]
    lib.lepaute_liebn_init.restype = None
    lib.lepaute_liebn_so3_normalize.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(LePauteLieBnState),
    ]
    lib.lepaute_liebn_so3_normalize.restype = ctypes.c_int
    lib.lepaute_liebn_so3_apply.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(LePauteLieBnState),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_liebn_so3_apply.restype = ctypes.c_int
    lib.lepaute_liebn_spd_normalize.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.lepaute_liebn_spd_normalize.restype = ctypes.c_int

    # -- 4. Clifford Cl(3,0) ------------------------------------------------
    lib.lepaute_multivector_zero.argtypes = [ctypes.POINTER(LePauteMultivector)]
    lib.lepaute_multivector_zero.restype = None
    lib.lepaute_multivector_scalar.argtypes = [
        ctypes.c_double,
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_multivector_scalar.restype = None
    lib.lepaute_multivector_vector.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_multivector_vector.restype = None
    lib.lepaute_clifford_product.argtypes = [
        ctypes.POINTER(LePauteMultivector),
        ctypes.POINTER(LePauteMultivector),
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_clifford_product.restype = None
    lib.lepaute_clifford_reverse.argtypes = [
        ctypes.POINTER(LePauteMultivector),
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_clifford_reverse.restype = None
    lib.lepaute_clifford_grade.argtypes = [
        ctypes.POINTER(LePauteMultivector),
        ctypes.c_int,
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_clifford_grade.restype = None
    lib.lepaute_clifford_grade_norm.argtypes = [
        ctypes.POINTER(LePauteMultivector),
        ctypes.c_int,
    ]
    lib.lepaute_clifford_grade_norm.restype = ctypes.c_double
    lib.lepaute_clifford_pseudoscalar.argtypes = [
        ctypes.POINTER(LePauteMultivector)
    ]
    lib.lepaute_clifford_pseudoscalar.restype = ctypes.c_double
    lib.lepaute_clifford_rotate.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(LePauteMultivector),
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_clifford_rotate.restype = None
    lib.lepaute_clifford_pool.argtypes = [
        ctypes.POINTER(LePauteMultivector),
        ctypes.c_int,
        ctypes.POINTER(LePauteMultivector),
    ]
    lib.lepaute_clifford_pool.restype = None
    lib.lepaute_clifford_chirality.argtypes = [
        ctypes.POINTER(LePauteMultivector),
        ctypes.c_int,
    ]
    lib.lepaute_clifford_chirality.restype = ctypes.c_double

    # -- 3. Flow equivariance ----------------------------------------------
    lib.lepaute_flow_propagate.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(LePauteSe3),
    ]
    lib.lepaute_flow_propagate.restype = None
    lib.lepaute_flow_adjoint_twist.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_flow_adjoint_twist.restype = None
    lib.lepaute_flow_equivariance_residual.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
    ]
    lib.lepaute_flow_equivariance_residual.restype = ctypes.c_double
    lib.lepaute_flow_equivariant_update.argtypes = [
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(LePauteSe3),
        ctypes.c_double,
        ctypes.POINTER(LePauteSe3),
    ]
    lib.lepaute_flow_equivariant_update.restype = None

    # -- 2. Soft (tunable) equivariance ------------------------------------
    lib.lepaute_soft_equivariance_blend.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_soft_equivariance_blend.restype = None
    lib.lepaute_soft_equivariance_bound.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.lepaute_soft_equivariance_bound.restype = ctypes.c_double
    lib.lepaute_soft_equivariance_project.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
    ]
    lib.lepaute_soft_equivariance_project.restype = ctypes.c_double

    # -- 6b. Equivariance-aware structured pruning -------------------------
    lib.lepaute_equivariant_prune_mask.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.lepaute_equivariant_prune_mask.restype = ctypes.c_int


def _bind_real_geometry_groupoid(lib):
    """Bind the (optional) Lie groupoid / algebroid object-model kernels."""
    lib.lepaute_groupoid_init.argtypes = [ctypes.POINTER(LePauteGroupoid)]
    lib.lepaute_groupoid_init.restype = None
    lib.lepaute_groupoid_add_object.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.POINTER(LePauteSe3),
        ctypes.c_double,
    ]
    lib.lepaute_groupoid_add_object.restype = ctypes.c_int
    lib.lepaute_groupoid_add_arrow.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(LePauteSe3),
        ctypes.c_double,
    ]
    lib.lepaute_groupoid_add_arrow.restype = ctypes.c_int
    lib.lepaute_groupoid_identity.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.c_int,
        ctypes.POINTER(LePauteSe3),
    ]
    lib.lepaute_groupoid_identity.restype = ctypes.c_int
    lib.lepaute_groupoid_inverse.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.c_int,
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.lepaute_groupoid_inverse.restype = ctypes.c_int
    lib.lepaute_groupoid_compose.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(LePauteSe3),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_groupoid_compose.restype = ctypes.c_int
    lib.lepaute_groupoid_act_feature.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_groupoid_act_feature.restype = ctypes.c_int
    lib.lepaute_algebroid_anchor.argtypes = [
        ctypes.POINTER(LePauteGroupoid),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.lepaute_algebroid_anchor.restype = ctypes.c_int
    lib.lepaute_groupoid_partial_gain.argtypes = [
        ctypes.POINTER(LePauteGroupoid)
    ]
    lib.lepaute_groupoid_partial_gain.restype = ctypes.c_double
    lib.lepaute_groupoid_global_leak.argtypes = [
        ctypes.POINTER(LePauteGroupoid)
    ]
    lib.lepaute_groupoid_global_leak.restype = ctypes.c_double


_HAS_REALGEOM = False
if _c_lib is not None:
    try:
        _bind_real_geometry(_c_lib)
        _HAS_REALGEOM = True
        logger.info("[Geometry C-Core] real-geometry kernels loaded")
    except AttributeError as e:
        logger.warning(
            f"[Geometry C-Core] Real-geometry symbols missing, Python fallback: {e}"
        )

_HAS_REALGEOM_GROUPOID = False
if _c_lib is not None:
    try:
        _bind_real_geometry_groupoid(_c_lib)
        _HAS_REALGEOM_GROUPOID = True
        logger.info("[Geometry C-Core] Lie-groupoid kernels loaded")
    except AttributeError as e:
        logger.warning(
            f"[Geometry C-Core] Lie-groupoid symbols missing, Python fallback: {e}"
        )

# The Sim(3) pyramid solver lives in core/src/optimization.c and may land
# independently of the realgeom.c kernels, so it gets its own flag.
_HAS_SIM3_OPTIMIZATION = False
if _c_lib is not None:
    try:
        _c_lib.lepaute_lm_refine_sim3_pyramid.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(LePauteIntrinsics),
            ctypes.POINTER(LePauteGnConfig),
            ctypes.POINTER(LePauteSim3),
        ]
        _c_lib.lepaute_lm_refine_sim3_pyramid.restype = ctypes.c_double
        _HAS_SIM3_OPTIMIZATION = True
        logger.info("[Geometry C-Core] Sim(3) photometric LM symbols loaded")
    except AttributeError as e:
        logger.warning(
            f"[Geometry C-Core] Sim(3) LM symbol missing, Python fallback: {e}"
        )


def _np_to_sim3(S_np: np.ndarray) -> "LePauteSim3":
    S = LePauteSim3()
    flat = np.asarray(S_np, dtype=np.float64).ravel()
    for i in range(16):
        S.data[i] = float(flat[i])
    return S


def _sim3_to_np(S: "LePauteSim3") -> np.ndarray:
    return np.ctypeslib.as_array(S.data).reshape(4, 4).astype(np.float64, copy=True)


def _np_to_se3(T_np: np.ndarray) -> "LePauteSe3":
    T = LePauteSe3()
    flat = np.asarray(T_np, dtype=np.float64).ravel()
    for i in range(16):
        T.data[i] = float(flat[i])
    return T


def _se3_to_np(T: "LePauteSe3") -> np.ndarray:
    return np.ctypeslib.as_array(T.data).reshape(4, 4).astype(np.float64, copy=True)


def _sim3_exp_np_local(xi7: np.ndarray) -> np.ndarray:
    """Small self-contained Sim(3) exp for ``S_init`` (7,) arguments.

    Kept local to ``geometry.py`` so the module has no import cycle with
    ``real_geometry.py``; double precision, standard closed form.
    """
    xi = np.asarray(xi7, dtype=np.float64).ravel()
    rho, phi, sigma = xi[:3], xi[3:6], float(xi[6])
    theta = float(np.linalg.norm(phi))
    K = np.array([[0.0, -phi[2], phi[1]],
                  [phi[2], 0.0, -phi[0]],
                  [-phi[1], phi[0], 0.0]], dtype=np.float64)
    K2 = K @ K
    if theta < 1e-4:
        A = 1.0 - theta ** 2 / 6.0 + theta ** 4 / 120.0
        Bc = 0.5 - theta ** 2 / 24.0 + theta ** 4 / 720.0
        C = 1.0 / 6.0 - theta ** 2 / 120.0 + theta ** 4 / 5040.0
    else:
        A = np.sin(theta) / theta
        Bc = (1.0 - np.cos(theta)) / theta ** 2
        C = (theta - np.sin(theta)) / theta ** 3
    R = np.eye(3) + A * K + Bc * K2
    Jl = np.eye(3) + Bc * K + C * K2
    s = float(np.exp(sigma))
    S = np.eye(4, dtype=np.float64)
    S[:3, :3] = s * R
    S[:3, 3] = s * (Jl @ rho)
    return S


def skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    if _c_lib is not None and not v.requires_grad:
        B = v.shape[0]
        v_np = v.detach().cpu().numpy().astype(np.float64)
        out_np = np.zeros((B, 3, 3), dtype=np.float64)
        for i in range(B):
            _c_lib.lepaute_skew_symmetric(
                v_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        return torch.from_numpy(out_np).to(device=v.device, dtype=v.dtype)

    with mps_safe(v.device):
        B = v.shape[0]
        zero = torch.zeros(B, device=v.device, dtype=v.dtype)
        return torch.stack([
            zero, -v[:, 2],  v[:, 1],
            v[:, 2],  zero, -v[:, 0],
           -v[:, 1],  v[:, 0],  zero
        ], dim=1).view(B, 3, 3)


def se3_exp_map(xi: torch.Tensor) -> torch.Tensor:
    if _c_lib is not None and not xi.requires_grad:
        B = xi.shape[0]
        xi_np = xi.detach().cpu().numpy().astype(np.float64)
        T_np = np.zeros((B, 4, 4), dtype=np.float64)
        for i in range(B):
            tangent = LePauteTangent()
            for j in range(6):
                tangent.data[j] = xi_np[i, j]
            se3 = LePauteSe3()
            _c_lib.lepaute_se3_exp(ctypes.byref(tangent), ctypes.byref(se3))
            T_np[i] = np.ctypeslib.as_array(se3.data).reshape(4, 4)
        return torch.from_numpy(T_np).to(device=xi.device, dtype=xi.dtype)

    with mps_safe(xi.device):
        B = xi.shape[0]
        rho, phi = xi[:, :3], xi[:, 3:]
        theta_sq = torch.sum(phi ** 2, dim=1, keepdim=True)
        theta = torch.sqrt(torch.clamp(theta_sq, min=1e-20))

        T = torch.eye(4, device=xi.device, dtype=xi.dtype).unsqueeze(0).repeat(B, 1, 1)
        zero = torch.zeros(B, device=xi.device, dtype=xi.dtype)
        K = torch.stack([
            zero, -phi[:, 2],  phi[:, 1],
            phi[:, 2],  zero, -phi[:, 0],
           -phi[:, 1],  phi[:, 0],  zero
        ], dim=1).view(B, 3, 3)
        K2 = torch.bmm(K, K)

        mask_large = (theta.squeeze(1) > 1e-4)
        mask_small = ~mask_large

        if mask_large.any():
            th = theta[mask_large]
            th2 = th ** 2
            A = torch.sin(th) / th
            Bcoef = (1.0 - torch.cos(th)) / th2
            C = (1.0 - A) / th2
            I = torch.eye(3, device=xi.device, dtype=xi.dtype).unsqueeze(0).expand(mask_large.sum(), -1, -1)
            Kl, K2l = K[mask_large], K2[mask_large]
            T[mask_large, :3, :3] = I + A.unsqueeze(-1) * Kl + Bcoef.unsqueeze(-1) * K2l
            V = I + Bcoef.unsqueeze(-1) * Kl + C.unsqueeze(-1) * K2l
            T[mask_large, :3, 3] = torch.bmm(V, rho[mask_large].unsqueeze(-1)).squeeze(-1)

        if mask_small.any():
            th2 = theta_sq[mask_small]
            A = 1.0 - th2 / 6.0 + (th2 * th2) / 120.0
            Bcoef = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
            C = 1.0 / 6.0 - th2 / 120.0 + (th2 * th2) / 5040.0
            I = torch.eye(3, device=xi.device, dtype=xi.dtype).unsqueeze(0).expand(mask_small.sum(), -1, -1)
            Ks, K2s = K[mask_small], K2[mask_small]
            T[mask_small, :3, :3] = I + A.unsqueeze(-1) * Ks + Bcoef.unsqueeze(-1) * K2s
            V = I + Bcoef.unsqueeze(-1) * Ks + C.unsqueeze(-1) * K2s
            T[mask_small, :3, 3] = torch.bmm(V, rho[mask_small].unsqueeze(-1)).squeeze(-1)

        return T


def se3_log_map(T: torch.Tensor) -> torch.Tensor:
    if _c_lib is not None and not T.requires_grad:
        B = T.shape[0]
        T_np = T.detach().cpu().numpy().astype(np.float64)
        xi_np = np.zeros((B, 6), dtype=np.float64)
        for i in range(B):
            se3 = LePauteSe3()
            for j in range(16):
                se3.data[j] = T_np[i].flat[j]
            tangent = LePauteTangent()
            _c_lib.lepaute_se3_log(ctypes.byref(se3), ctypes.byref(tangent))
            xi_np[i] = np.ctypeslib.as_array(tangent.data)
        return torch.from_numpy(xi_np).to(device=T.device, dtype=T.dtype)

    with mps_safe(T.device):
        B = T.shape[0]
        R = T[:, :3, :3]
        t = T[:, :3, 3]
        trace_R = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
        cos_theta = torch.clamp((trace_R - 1.0) * 0.5, -1.0, 1.0)
        theta = torch.acos(cos_theta)

        xi = torch.zeros(B, 6, device=T.device, dtype=T.dtype)
        phi_raw = torch.stack([
            R[:, 2, 1] - R[:, 1, 2],
            R[:, 0, 2] - R[:, 2, 0],
            R[:, 1, 0] - R[:, 0, 1]
        ], dim=1)

        mask_small = (theta < 1e-4)
        mask_pi    = (theta > (torch.pi - 1e-3))
        mask_large = ~(mask_small | mask_pi)

        if mask_large.any():
            th = theta[mask_large].unsqueeze(-1)
            sin_th = torch.sin(th)
            phi_l = (th / (2.0 * sin_th)) * phi_raw[mask_large]
            xi[mask_large, 3:] = phi_l
            K = skew_symmetric(phi_l)
            K2 = torch.bmm(K, K)
            I = torch.eye(3, device=T.device, dtype=T.dtype).unsqueeze(0).expand(mask_large.sum(), -1, -1)
            half_th = th * 0.5
            coef = (1.0 - (th * torch.cos(half_th)) / (2.0 * torch.sin(half_th))) / (th ** 2)
            V_inv = I - 0.5 * K + coef * K2
            xi[mask_large, :3] = torch.bmm(V_inv, t[mask_large].unsqueeze(-1)).squeeze(-1)

        if mask_small.any():
            phi_s = 0.5 * phi_raw[mask_small]
            xi[mask_small, 3:] = phi_s
            K = skew_symmetric(phi_s)
            K2 = torch.bmm(K, K)
            I = torch.eye(3, device=T.device, dtype=T.dtype).unsqueeze(0).expand(mask_small.sum(), -1, -1)
            V_inv = I - 0.5 * K + (1.0 / 12.0) * K2
            xi[mask_small, :3] = torch.bmm(V_inv, t[mask_small].unsqueeze(-1)).squeeze(-1)

        if mask_pi.any():
            th = theta[mask_pi].unsqueeze(-1)
            R_pi = R[mask_pi]
            t_pi = t[mask_pi]
            A = (R_pi + torch.eye(3, device=T.device, dtype=T.dtype).unsqueeze(0)) * 0.5
            diag_A = torch.diagonal(A, dim1=-2, dim2=-1)
            max_idx = torch.argmax(diag_A, dim=-1)
            batch_idx = torch.arange(R_pi.shape[0], device=T.device)
            v = A[batch_idx, :, max_idx]
            v = v / torch.clamp(torch.norm(v, dim=-1, keepdim=True), min=1e-10)
            sign = torch.sign(torch.sum(v * phi_raw[mask_pi], dim=-1, keepdim=True))
            sign = torch.where(sign == 0, torch.ones_like(sign), sign)
            v = v * sign
            phi_pi = th * v
            xi[mask_pi, 3:] = phi_pi
            K = skew_symmetric(phi_pi)
            K2 = torch.bmm(K, K)
            I = torch.eye(3, device=T.device, dtype=T.dtype).unsqueeze(0).expand(mask_pi.sum(), -1, -1)
            half_th = th * 0.5
            coef = (1.0 - (th * torch.cos(half_th)) / (2.0 * torch.sin(half_th))) / (th ** 2)
            V_inv = I - 0.5 * K + coef * K2
            xi[mask_pi, :3] = torch.bmm(V_inv, t_pi.unsqueeze(-1)).squeeze(-1)

        return xi


def se3_adjoint(T: torch.Tensor) -> torch.Tensor:
    if _c_lib is not None and not T.requires_grad:
        B = T.shape[0]
        T_np = T.detach().cpu().numpy().astype(np.float64)
        Ad_np = np.zeros((B, 6, 6), dtype=np.float64)
        for i in range(B):
            se3 = LePauteSe3()
            for j in range(16):
                se3.data[j] = T_np[i].flat[j]
            Ad = (ctypes.c_double * 36)()
            _c_lib.lepaute_se3_adjoint(ctypes.byref(se3), Ad)
            Ad_np[i] = np.ctypeslib.as_array(Ad).reshape(6, 6)
        return torch.from_numpy(Ad_np).to(device=T.device, dtype=T.dtype)

    with mps_safe(T.device):
        B = T.shape[0]
        R = T[:, :3, :3]
        t = T[:, :3, 3]
        t_hat = skew_symmetric(t)
        t_hat_R = torch.bmm(t_hat, R)
        zeros = torch.zeros(B, 3, 3, device=T.device, dtype=T.dtype)
        top = torch.cat([R, t_hat_R], dim=2)
        bottom = torch.cat([zeros, R], dim=2)
        return torch.cat([top, bottom], dim=1)


def so3_left_jacobian(phi: torch.Tensor) -> torch.Tensor:
    if _c_lib is not None and not phi.requires_grad:
        B = phi.shape[0]
        phi_np = phi.detach().cpu().numpy().astype(np.float64)
        Jl_np = np.zeros((B, 3, 3), dtype=np.float64)
        for i in range(B):
            _c_lib.lepaute_so3_left_jacobian(
                phi_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                Jl_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        return torch.from_numpy(Jl_np).to(device=phi.device, dtype=phi.dtype)

    with mps_safe(phi.device):
        B = phi.shape[0]
        theta_sq = torch.sum(phi ** 2, dim=1, keepdim=True)
        theta = torch.sqrt(torch.clamp(theta_sq, min=1e-20))
        K = skew_symmetric(phi)
        K2 = torch.bmm(K, K)
        I = torch.eye(3, device=phi.device, dtype=phi.dtype).unsqueeze(0).expand(B, -1, -1)
        mask_large = (theta.squeeze(1) > 1e-4)
        Bcoef = torch.where(mask_large.unsqueeze(-1),
                            (1.0 - torch.cos(theta)) / theta_sq,
                            0.5 - theta_sq / 24.0)
        A = torch.sin(theta) / theta
        Ccoef = torch.where(mask_large.unsqueeze(-1),
                            (1.0 - A) / theta_sq,
                            1.0 / 6.0 - theta_sq / 120.0)
        return I + Bcoef.unsqueeze(-1) * K + Ccoef.unsqueeze(-1) * K2


def so3_left_jacobian_inv(phi: torch.Tensor) -> torch.Tensor:
    if _c_lib is not None and not phi.requires_grad:
        B = phi.shape[0]
        phi_np = phi.detach().cpu().numpy().astype(np.float64)
        Jl_inv_np = np.zeros((B, 3, 3), dtype=np.float64)
        for i in range(B):
            _c_lib.lepaute_so3_left_jacobian_inv(
                phi_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                Jl_inv_np[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        return torch.from_numpy(Jl_inv_np).to(device=phi.device, dtype=phi.dtype)

    with mps_safe(phi.device):
        B = phi.shape[0]
        theta_sq = torch.sum(phi ** 2, dim=1, keepdim=True)
        theta = torch.sqrt(torch.clamp(theta_sq, min=1e-20))
        K = skew_symmetric(phi)
        K2 = torch.bmm(K, K)
        I = torch.eye(3, device=phi.device, dtype=phi.dtype).unsqueeze(0).expand(B, -1, -1)
        mask_large = (theta.squeeze(1) > 1e-4)
        half_th = theta * 0.5
        coef = torch.where(
            mask_large.unsqueeze(-1),
            (1.0 - (theta * torch.cos(half_th)) / (2.0 * torch.sin(half_th))) / theta_sq,
            torch.full_like(theta_sq, 1.0 / 12.0)
        )
        return I - 0.5 * K + coef.unsqueeze(-1) * K2

def compose_poses(T_global: torch.Tensor, T_rel: torch.Tensor) -> torch.Tensor:
    with mps_safe(T_global.device):
        return torch.bmm(T_global, T_rel)

def lm_refine_pose_pyramid(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    *,
    num_levels: int = 3,
    max_iters: int = 10,
    huber_delta: float = 10.0,
    use_robust: bool = True,
    initial_lambda: float = 1e-3,
    min_grad_thresh: float = 25.0,
    T_init: np.ndarray = None,
    scale_prior: float = 1.0,
) -> tuple[np.ndarray, float]:
    if not _HAS_OPTIMIZATION:
        raise RuntimeError("C optimization symbols not available")

    assert ref_gray.dtype == np.uint8 and cur_gray.dtype == np.uint8
    assert ref_gray.ndim == 2 and cur_gray.ndim == 2
    h, w = ref_gray.shape

    ref_c = np.ascontiguousarray(ref_gray, dtype=np.uint8)
    cur_c = np.ascontiguousarray(cur_gray, dtype=np.uint8)

    inv_d_val = 1.0 / max(float(scale_prior), 0.1)
    inv_depth = np.full((h, w), inv_d_val, dtype=np.float32)
    inv_depth_c = np.ascontiguousarray(inv_depth)

    K = LePauteIntrinsics(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy))

    cfg = LePauteGnConfig(
        num_levels=int(num_levels),
        max_iters_per_level=int(max_iters),
        huber_delta=float(huber_delta),
        use_robust_loss=1 if use_robust else 0,
        initial_lm_lambda=float(initial_lambda),
        min_grad_thresh=float(min_grad_thresh),
    )

    T = LePauteSe3()
    if T_init is not None:
        T_flat = np.asarray(T_init, dtype=np.float64).ravel()
        for i in range(16):
            T.data[i] = T_flat[i]
    else:
        for i in range(16):
            T.data[i] = 0.0
        T.data[0] = T.data[5] = T.data[10] = T.data[15] = 1.0

    photo_a = ctypes.c_double(1.0)
    photo_b = ctypes.c_double(0.0)

    cost = _c_lib.lepaute_lm_refine_pose_pyramid(
        ref_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cur_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        inv_depth_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(w),
        ctypes.c_int(h),
        ctypes.byref(K),
        ctypes.byref(cfg),
        ctypes.byref(T),
        ctypes.byref(photo_a),
        ctypes.byref(photo_b),
    )

    tangent = LePauteTangent()
    _c_lib.lepaute_se3_log(ctypes.byref(T), ctypes.byref(tangent))
    xi = np.ctypeslib.as_array(tangent.data).copy()

    score = float(1.0 / (1.0 + np.sqrt(max(cost, 0.0))))
    score = float(np.clip(score, 0.0, 0.95))

    return xi.astype(np.float32), score


def has_c_optimization() -> bool:
    return _HAS_OPTIMIZATION


def lm_refine_sim3_pose_pyramid(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    *,
    num_levels: int = 3,
    max_iters: int = 10,
    huber_delta: float = 10.0,
    use_robust: bool = True,
    initial_lambda: float = 1e-3,
    min_grad_thresh: float = 25.0,
    S_init: np.ndarray = None,
):
    """7-DoF Sim(3) photometric pyramid LM refinement ().

    Mirrors the :func:`lm_refine_pose_pyramid` contract and returns
    ``(S (4,4) float64, xi6 (6,) float32, log_scale float, score float)``.
    """
    if not _HAS_SIM3_OPTIMIZATION:
        raise RuntimeError("C Sim(3) optimization symbols not available")

    assert ref_gray.dtype == np.uint8 and cur_gray.dtype == np.uint8
    assert ref_gray.ndim == 2 and cur_gray.ndim == 2
    h, w = ref_gray.shape

    ref_c = np.ascontiguousarray(ref_gray, dtype=np.uint8)
    cur_c = np.ascontiguousarray(cur_gray, dtype=np.uint8)

    intr = LePauteIntrinsics(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy))
    cfg = LePauteGnConfig(
        num_levels=int(num_levels),
        max_iters_per_level=int(max_iters),
        huber_delta=float(huber_delta),
        use_robust_loss=1 if use_robust else 0,
        initial_lm_lambda=float(initial_lambda),
        min_grad_thresh=float(min_grad_thresh),
    )

    if S_init is None:
        S = LePauteSim3()
        for i in range(16):
            S.data[i] = 0.0
        S.data[0] = S.data[5] = S.data[10] = S.data[15] = 1.0
    else:
        arr = np.asarray(S_init, dtype=np.float64)
        if arr.size == 7:
            arr = _sim3_exp_np_local(arr)
        arr = arr.reshape(4, 4)
        S = _np_to_sim3(arr)

    cost = _c_lib.lepaute_lm_refine_sim3_pyramid(
        ref_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cur_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(w),
        ctypes.c_int(h),
        ctypes.byref(intr),
        ctypes.byref(cfg),
        ctypes.byref(S),
    )

    S_out = _sim3_to_np(S)

    tangent = LePauteSim3Tangent()
    if _HAS_REALGEOM:
        _c_lib.lepaute_sim3_log(ctypes.byref(S), ctypes.byref(tangent))
        xi7 = np.ctypeslib.as_array(tangent.data).copy()
    else:  # pragma: no cover - LM solver implies the Sim(3) kernels exist
        xi7 = np.zeros(7, dtype=np.float64)
        xi7[6] = float(np.log(max(_sim3_scale_np_local(S_out), 1e-12)))

    score = float(1.0 / (1.0 + np.sqrt(max(cost, 0.0))))
    score = float(np.clip(score, 0.0, 0.95))

    return (
        S_out,
        xi7[:6].astype(np.float32),
        float(xi7[6]),
        score,
    )


def _sim3_scale_np_local(S_np: np.ndarray) -> float:
    A = np.asarray(S_np, dtype=np.float64)[:3, :3]
    det = float(np.linalg.det(A))
    return float(np.sign(det) * (abs(det) ** (1.0 / 3.0)))


def has_c_sim3_optimization() -> bool:
    """True when the native 7-DoF Sim(3) pyramid LM solver is available."""
    return _HAS_SIM3_OPTIMIZATION