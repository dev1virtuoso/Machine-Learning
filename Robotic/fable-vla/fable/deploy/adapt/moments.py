"""Streaming, memory-bounded task moments for the on-robot forgetting certificate.

What this module provides
-------------------------
The adaptation worker turns a stream of labelled action-head samples
``(h in R^d, y in R^m)`` into the three summaries the certificate needs, **without
ever materialising the d x d input covariance**:

* ``sketch`` -- a rank-``k`` spectral summary of ``Sigma_t = E[h h^T]`` (``U (d,k)``,
  ``lam (k,)`` and the **exact** trace ``tr(Sigma_t)``),
* ``cross``  -- ``E[h y^T]`` of shape ``(d, m)``,
* ``mean`` = ``E[h]``, ``n`` and ``mean_yy`` = ``E[||y||^2]``.

With those, the exact Theorem-1 forgetting identity of
:mod:`fable.theory.linear_regression` is evaluable data-free: the residual
correlation is ``G_t = W_ref Sigma_t - E[y h^T]`` (shape ``(m, d)``) and the
reference loss is ``E||W_ref h - y||^2``.

The spectral sketch is *not* implemented here: it is delegated to
:class:`fable.certify.sketch.SpectrumFitter` (randomized range finder), so the
certificate stack owns its accuracy and its storage precision.  This module owns
the exact moments, the shape/finiteness contract, serialisation, and the
data-free evaluation helpers.

Memory model
------------
At the deployment geometry of a 3B VLA action head, ``d = 4096`` and
``m = 56`` (a flattened 7-DoF x 8-step action chunk)::

    component                shape         dtype      bytes
    ----------------------   -----------   --------   -------------
    cross = E[h y^T]         (4096, 56)    float64    1,835,008   (1.75 MiB)
    mean  = E[h]             (4096,)       float64       32,768   (32 KiB)
    sketch U                 (4096, 64)    float16      524,288   (512 KiB)
    sketch U                 (4096, 64)    float64    2,097,152   (2.00 MiB)
    sketch lam               (64,)         float64          512
    exact trace              1             float64            8
    ------------------------------------------------------------------
    per-layer cert summary, float16 storage       ~2.3 MiB  (incl. cross)
    per-layer cert summary, float64 storage       ~3.8 MiB  (incl. cross)

The dense covariance ``Sigma = E[h h^T]`` would be ``4096 x 4096`` float64 =
**128 MiB (134,217,728 bytes) per layer**; it is never formed.  The accumulator's own exact
state is ``d*m*8 + d*8`` bytes (1.78 MiB at the geometry above) plus the certify
fitter's streaming projections ``R`` and ``A`` (``2 * d * projection_rank`` float64
= 8 MiB at ``d = 4096, projection_rank = 128``), i.e. **~9.8 MiB** per adaptively
tracked layer -- versus 128 MiB (134,217,728 bytes) for the dense covariance alone.  Input batches are
processed in chunks of :data:`CHUNK_ROWS` rows, so the transient working set is
about one converted chunk (``CHUNK_ROWS * d * 8`` = 8 MiB at ``d = 4096``) plus the
fitter's ``(n, projection_rank)`` projection, and does not scale with the batch
size.
``TaskMoments.sigma_dense`` exists only for tests/audits and refuses to allocate
above :data:`DENSE_GUARD_DIM` (2048) columns.

Guarantees and approximations
-----------------------------
* ``mean``, ``cross``, ``mean_yy`` and ``n`` are accumulated in float64 and are
  exact to floating-point summation error.
* The **trace is exact**: it is the mean of ``||h||^2`` over all samples, so the
  residual mass ``tr(Sigma) - sum(lam)`` that the certificate charges for the
  discarded directions is exact even though the retained subspace is approximate
  (for a quantized sketch the certify fitter adds its quantization slack to that
  charge).
* The retained eigenpairs come from a randomized range finder
  (:class:`~fable.certify.sketch.SpectrumFitter`) and are approximate; the
  section "Guarantees" of :mod:`fable.certify.sketch` governs their error.
* ``TaskMoments.ref_loss`` and ``mean_loss_from_moments`` match a direct dense
  ``E||W h - y||^2`` to ~1e-9 when the sketch is exact.  With a truncated sketch
  the discarded mass is charged isotropically
  (``residual_mass / d`` per direction), which is the same completion used by
  :meth:`TaskLossMoments.sigma_dense` in the research core; the error is bounded
  by ``residual_mass * ||W||_2^2``.

``finalize`` does not mutate the accumulator: the moment sums are only read, and
``SpectrumFitter.finalize`` is required to be a pure (idempotent) operation.  If a
fitter implementation were consumed by ``finalize``, a second ``finalize`` call
would be wrong -- tests check repeatability.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import MISSING as _DC_MISSING
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Dict, Optional

import numpy as np

__all__ = [
    "TaskMoments",
    "MomentAccumulator",
    "mean_loss_from_moments",
    "CHUNK_ROWS",
    "DENSE_GUARD_DIM",
]


# --------------------------------------------------------------------------------------
# Cross-subsystem imports (certify stack)
# --------------------------------------------------------------------------------------
# ``fable.certify`` is developed in parallel with this module.  Import it eagerly
# when it is available (the normal case at runtime) and resolve lazily otherwise, so
# that ``import fable.deploy.adapt`` never fails just because of import order.  A
# missing certify stack is a hard error at use time, not at import time.
try:  # pragma: no cover - exercised by the tests via a local stub
    from ...certify.sketch import SpectrumFitter
except ImportError:  # pragma: no cover - certify stack not landed yet
    SpectrumFitter = None  # type: ignore[assignment]

try:  # pragma: no cover - only the type of the field, never evaluated at runtime
    from ...certify.sketch import SpectralSketch
except ImportError:  # pragma: no cover
    SpectralSketch = None  # type: ignore[assignment]

try:  # pragma: no cover
    from ...certify.predictor import TaskStats
except ImportError:  # pragma: no cover
    TaskStats = None  # type: ignore[assignment]

_ALLOWED_STORAGE_DTYPES = ("float16", "float32", "float64")

#: Maximum dense covariance dimension :meth:`TaskMoments.sigma_dense` will allocate.
#: 2048 float64 columns are 32 MiB; the production width (4096) is 128 MiB and is
#: deliberately refused (the certificate never needs it).
DENSE_GUARD_DIM = 2048

#: Rows per internal chunk in :meth:`MomentAccumulator.update`.  Bounds the transient
#: working set to ``2 * CHUNK_ROWS * dim * 8`` bytes regardless of batch size.
CHUNK_ROWS = 256

_MISSING = object()


def _spectrum_fitter_cls():
    """Return :class:`fable.certify.sketch.SpectrumFitter`, importing it lazily."""
    global SpectrumFitter
    if SpectrumFitter is None:
        try:
            from ...certify.sketch import SpectrumFitter as _cls
        except ImportError as exc:  # pragma: no cover - depends on load order
            raise ImportError(
                "fable.deploy.adapt.moments requires fable.certify.sketch.SpectrumFitter "
                "for the rank-k spectral sketch; the certify stack is not importable "
                "in this process"
            ) from exc
        SpectrumFitter = _cls
    return SpectrumFitter


def _spectral_sketch_cls():
    """Return :class:`fable.certify.sketch.SpectralSketch`, importing it lazily."""
    global SpectralSketch
    if SpectralSketch is None:
        try:
            from ...certify.sketch import SpectralSketch as _cls
        except ImportError as exc:  # pragma: no cover - depends on load order
            raise ImportError(
                "fable.deploy.adapt.moments requires fable.certify.sketch.SpectralSketch "
                "to deserialise task moments; the certify stack is not importable in "
                "this process"
            ) from exc
        SpectralSketch = _cls
    return SpectralSketch


def _task_stats_cls():
    """Return :class:`fable.certify.predictor.TaskStats`, importing it lazily."""
    global TaskStats
    if TaskStats is None:
        try:
            from ...certify.predictor import TaskStats as _cls
        except ImportError as exc:  # pragma: no cover - depends on load order
            raise ImportError(
                "fable.deploy.adapt.moments.to_task_stats requires "
                "fable.certify.predictor.TaskStats; the certify stack is not importable "
                "in this process"
            ) from exc
        TaskStats = _cls
    return TaskStats


# --------------------------------------------------------------------------------------
# Duck-typed access to the certify spectral sketch
# --------------------------------------------------------------------------------------
# The deployment module owns the *contract* (``U``, ``lam``, an exact ``trace``) but
# not the class, so it stays tolerant about the exact attribute spelling.  Everything
# below is a thin adapter; there is no spectral algorithm in this module.
_SKETCH_U_NAMES = ("U", "eigvecs", "eigenvectors", "basis")
_SKETCH_LAM_NAMES = ("lam", "lambdas", "eigvals", "eigenvalues", "spectrum")
_SKETCH_TRACE_NAMES = ("trace", "total_trace", "trace_total")


def _sketch_field(sketch: Any, names: tuple, what: str):
    for name in names:
        value = getattr(sketch, name, _MISSING)
        if value is not _MISSING:
            return value
    raise TypeError(
        f"spectral sketch {type(sketch).__name__} does not expose {what} "
        f"(looked for {', '.join(names)}); fable.certify.sketch.SpectralSketch must "
        "provide U, lam and the exact trace"
    )


def _sketch_U(sketch: Any) -> np.ndarray:
    U = np.asarray(_sketch_field(sketch, _SKETCH_U_NAMES, "U (d, k) eigenvectors"), dtype=np.float64)
    if U.ndim != 2:
        raise ValueError(f"sketch U must be 2-D, got shape {U.shape}")
    return U


def _sketch_lam(sketch: Any) -> np.ndarray:
    lam = np.asarray(_sketch_field(sketch, _SKETCH_LAM_NAMES, "lam (k,) eigenvalues"), dtype=np.float64)
    return lam.reshape(-1)


def _sketch_trace(sketch: Any) -> float:
    trace = _sketch_field(sketch, _SKETCH_TRACE_NAMES, "the exact trace")
    return float(trace)


def _sketch_residual_mass(sketch: Any) -> float:
    """Trace mass outside the retained subspace (exact when the trace is exact)."""
    try:
        res = sketch.residual_mass
        return float(res() if callable(res) else res)
    except (AttributeError, TypeError):  # pragma: no cover - unusual sketch classes
        pass
    return float(max(_sketch_trace(sketch) - float(_sketch_lam(sketch).sum()), 0.0))


def _sketch_nbytes(sketch: Any) -> int:
    nbytes = getattr(sketch, "nbytes", None)
    if callable(nbytes):
        return int(nbytes())
    total = int(_sketch_U(sketch).nbytes) + int(_sketch_lam(sketch).nbytes) + 8
    extra = getattr(sketch, "n", _MISSING)
    if extra is not _MISSING and isinstance(extra, (int, np.integer)):
        total += 8
    return total


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy containers/scalars into JSON-safe Python objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sketch_to_dict(sketch: Any) -> Dict[str, Any]:
    """Serialise a spectral sketch: prefer its own ``to_dict``, else the raw arrays."""
    to_dict = getattr(sketch, "to_dict", None)
    if callable(to_dict):
        return {"kind": "native", "state": _json_safe(to_dict())}
    return {
        "kind": "generic",
        "U": _json_safe(_sketch_U(sketch)),
        "U_dtype": _sketch_U(sketch).dtype.name,
        "lam": _json_safe(_sketch_lam(sketch)),
        "lam_dtype": _sketch_lam(sketch).dtype.name,
        "trace": float(_sketch_trace(sketch)),
        "n": int(getattr(sketch, "n", 0)),
    }


def _sketch_from_dict(raw: Dict[str, Any]):
    """Rebuild a spectral sketch from :func:`_sketch_to_dict` output."""
    kind = raw.get("kind", "generic")
    cls = _spectral_sketch_cls()
    if kind == "native":
        from_dict = getattr(cls, "from_dict", None)
        if not callable(from_dict):
            raise TypeError(
                f"{cls.__name__} was serialised through its to_dict(), but no "
                "from_dict() classmethod is available to load it back"
            )
        return from_dict(raw["state"])
    U = np.asarray(raw["U"], dtype=np.dtype(raw.get("U_dtype", "float64")))
    lam = np.asarray(raw["lam"], dtype=np.dtype(raw.get("lam_dtype", "float64")))
    trace = float(raw["trace"])
    n = int(raw.get("n", 0))
    # Prefer an explicit from_dict, then match constructor parameters by name.
    from_dict = getattr(cls, "from_dict", None)
    if callable(from_dict):
        return from_dict({"U": U.tolist(), "lam": lam.tolist(), "trace": trace, "n": n})
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError) as exc:  # pragma: no cover - exotic sketch class
        raise TypeError(f"cannot introspect {cls.__name__} constructor") from exc
    candidates = {"U": U, "lam": lam, "trace": trace, "n": n}
    kwargs = {}
    for name, param in sig.parameters.items():
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY) and name in candidates:
            kwargs[name] = candidates[name]
    return cls(**kwargs)


def _constructor_info(cls) -> tuple:
    """``(accepted_names, required_names)`` for ``cls(**kwargs)``; ``(None, None)`` if unknown."""
    if is_dataclass(cls):
        fs = fields(cls)
        allowed = {f.name for f in fs}
        required = {
            f.name
            for f in fs
            if f.default is _DC_MISSING and f.default_factory is _DC_MISSING  # type: ignore[misc]
        }
        return allowed, required
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic class
        return None, None
    kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    allowed = {name for name, p in params.items() if p.kind in kinds}
    required = {name for name, p in params.items() if p.kind in kinds and p.default is p.empty}
    return allowed, required


def _validate_storage_dtype(storage_dtype: str) -> str:
    dtype = str(storage_dtype)
    if dtype not in _ALLOWED_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {_ALLOWED_STORAGE_DTYPES}, got {storage_dtype!r}"
        )
    return dtype


# --------------------------------------------------------------------------------------
# TaskMoments
# --------------------------------------------------------------------------------------
@dataclass
class TaskMoments:
    """Data-free summary of one task at one adapted layer.

    Fields
    ------
    layer:
        Adapted-layer name (the key used by the certificate / adapter state).
    mean:
        ``E[h]`` of shape ``(d,)``, float64.
    sketch:
        Rank-``k`` spectral sketch of ``Sigma = E[h h^T]``: ``U (d, k)``, ``lam (k,)``
        and the exact trace.  Produced by
        :class:`fable.certify.sketch.SpectrumFitter`; only its contract
        (``U``/``lam``/``trace``) is used here.
    cross:
        ``E[h y^T]`` of shape ``(d, m)``, float64.  (The certificate's residual
        correlation is ``G = W_ref Sigma - cross.T``, shape ``(m, d)``; see
        :meth:`residual_corr`.)
    mean_yy:
        ``E[||y||^2]``, the label-only term of the reference loss.
    n:
        Number of samples used.
    storage_dtype:
        Precision the sketch is stored in (``"float16" | "float32" | "float64"``);
        recorded for the certificate store.  All moment arithmetic upcasts to
        float64.
    W_ref:
        Optional effective weight matrix ``(m, d)`` at registration time.  It is
        *not* required to use the moments, but :meth:`to_task_stats` needs it to
        compute ``ref_loss`` and ``G``; attach it with :meth:`attach_reference`.
    """

    layer: str
    mean: np.ndarray          # (d,) float64
    sketch: "SpectralSketch"  # rank-k spectral sketch with EXACT trace
    cross: np.ndarray         # (d, m) float64 == E[h y^T]
    mean_yy: float            # E[||y||^2]
    n: int
    storage_dtype: str = "float64"
    W_ref: Optional[np.ndarray] = None  # (m, d), optional registration-time weights

    def __post_init__(self) -> None:
        self.layer = str(self.layer)
        self.mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        if self.mean.ndim != 1:
            raise ValueError("mean must be a 1-D vector (d,)")
        d = int(self.mean.shape[0])
        self.cross = np.asarray(self.cross, dtype=np.float64)
        if self.cross.ndim != 2:
            raise ValueError(f"cross must be (d, m), got shape {self.cross.shape}")
        if self.cross.shape[0] != d:
            raise ValueError(
                f"cross has first dimension {self.cross.shape[0]} but mean has dimension {d}; "
                "cross is stored as E[h y^T] (d, m)"
            )
        self.mean_yy = float(self.mean_yy)
        self.n = int(self.n)
        self.storage_dtype = _validate_storage_dtype(self.storage_dtype)
        if self.W_ref is not None:
            self.W_ref = np.asarray(self.W_ref, dtype=np.float64)
            expected = (self.cross.shape[1], d)
            if self.W_ref.shape != expected:
                raise ValueError(f"W_ref must be {expected} (m, d), got {self.W_ref.shape}")
        # Contract checks against the sketch (shapes only -- no algorithm here).
        U = _sketch_U(self.sketch)
        lam = _sketch_lam(self.sketch)
        if U.shape[0] != d:
            raise ValueError(
                f"sketch U has {U.shape[0]} rows but mean/cross have dimension {d}"
            )
        if lam.shape[0] != U.shape[1]:
            raise ValueError(f"sketch U has {U.shape[1]} columns but lam has {lam.shape[0]} entries")
        if not math.isfinite(float(_sketch_trace(self.sketch))):
            raise ValueError("sketch trace must be finite")

    # -- geometry -----------------------------------------------------------------
    @property
    def dim(self) -> int:
        """``d``: the width of the adapted layer's input."""
        return int(self.mean.shape[0])

    @property
    def target_dim(self) -> int:
        """``m``: the flattened action/target dimension."""
        return int(self.cross.shape[1])

    @property
    def rank(self) -> int:
        """Retained spectral rank ``k``."""
        return int(_sketch_lam(self.sketch).shape[0])

    @property
    def trace(self) -> float:
        """Exact ``tr(Sigma) = E[||h||^2]``."""
        return float(_sketch_trace(self.sketch))

    @property
    def residual_mass(self) -> float:
        """Trace mass not represented by the retained eigenpairs.

        For an exactly stored sketch this is ``tr(Sigma) - sum(lam)``; for a
        quantized sketch the certify fitter adds the quantization slack, so this is
        exactly the tail charge the certificate's bounds use.
        """
        return _sketch_residual_mass(self.sketch)

    def sigma_dense(self, include_residual: bool = False) -> np.ndarray:
        """Dense retained covariance ``U diag(lam) U^T`` -- tests/audits only.

        Parameters
        ----------
        include_residual:
            Add the isotropic completion ``(residual_mass / d) I`` for the discarded
            spectral mass (the same convention as
            :meth:`fable.theory.linear_regression.TaskLossMoments.sigma_dense`).

        Raises
        ------
        RuntimeError
            If ``d > DENSE_GUARD_DIM`` (2048).  The production width is 4096, which
            would allocate 128 MiB; the certificate never needs the dense matrix,
            so this is a deliberate guard rather than an option.
        """
        d = self.dim
        if d > DENSE_GUARD_DIM:
            raise RuntimeError(
                f"sigma_dense is a test/audit helper: refusing to allocate a {d}x{d} "
                f"float64 matrix ({d * d * 8 / 2**20:.0f} MiB) for d > DENSE_GUARD_DIM "
                f"= {DENSE_GUARD_DIM}.  Use the sketch (U, lam, exact trace) instead."
            )
        U = _sketch_U(self.sketch)
        lam = _sketch_lam(self.sketch)
        sigma = (U * lam[None, :]) @ U.T
        if include_residual:
            residual = self.residual_mass
            if residual > 0.0:
                sigma = sigma + (residual / d) * np.eye(d)
        return sigma

    # -- certificate quantities ---------------------------------------------------
    def residual_corr(self, W_ref: np.ndarray) -> np.ndarray:
        """Residual correlation ``G_t = W_ref Sigma_hat - E[y h^T]``, shape ``(m, d)``.

        ``Sigma_hat`` is the retained sketch plus the isotropic residual completion,
        so when the sketch is exact this is exactly ``W_ref @ Sigma_dense - cross.T``
        -- the quantity that makes the Theorem-1 identity exact away from a
        stationary point.  Note the transpose: :attr:`cross` is stored as
        ``E[h y^T]`` (``d x m``) per the certificate contract, while ``G_t`` is
        ``E[y h^T]``-shaped (``m x d``) like ``W_ref``.
        """
        W = np.asarray(W_ref, dtype=np.float64)
        expected = (self.target_dim, self.dim)
        if W.shape != expected:
            raise ValueError(
                f"W_ref must be {expected} (m, d) for residual_corr, got {W.shape}; "
                "cross is E[h y^T] so G = W_ref @ Sigma - cross.T"
            )
        U = _sketch_U(self.sketch)
        lam = _sketch_lam(self.sketch)
        retained = (W @ U) @ (U * lam[None, :]).T  # W @ (U diag(lam) U^T)
        residual = self.residual_mass
        if residual > 0.0:
            retained = retained + (residual / self.dim) * W
        return retained - self.cross.T

    def ref_loss(self, W_ref: np.ndarray) -> float:
        """Mean squared loss ``E||W_ref h - y||^2``, evaluated data-free.

        Computed from the certificate summaries as

            ``tr(W_ref Sigma W_ref^T) - 2 <W_ref, E[h y^T]> + E||y||^2``

        with the discarded spectral mass charged isotropically.  Exactly equals the
        dense loss (to ~1e-9) when the sketch is exact; otherwise the error is
        bounded by ``residual_mass * ||W_ref||_2^2``.
        """
        return mean_loss_from_moments(W_ref, self)

    # -- TaskStats conversion -----------------------------------------------------
    def attach_reference(self, W_ref: np.ndarray) -> "TaskMoments":
        """Attach the registration-time reference weights ``(m, d)`` (in place)."""
        W = np.asarray(W_ref, dtype=np.float64)
        expected = (self.target_dim, self.dim)
        if W.shape != expected:
            raise ValueError(f"W_ref must be {expected} (m, d), got {W.shape}")
        self.W_ref = W.copy()
        return self

    def to_task_stats(self, task_id: int, budget_frac: float, floor: float = 1e-6) -> "TaskStats":
        """Build the certify stack's :class:`TaskStats` record for this task.

        ``TaskStats`` is defined by :mod:`fable.certify.predictor` (developed in
        parallel); it is constructed by matching this module's values against the
        class's declared fields, so extra fields never break integration and a
        genuinely required missing field raises a clear error.

        Requires :meth:`attach_reference` (or the ``W_ref`` field) to be set: the
        reference loss and the residual correlation ``G`` are both defined at the
        registration-time weight.
        """
        cls = _task_stats_cls()
        if self.W_ref is None:
            raise ValueError(
                f"cannot build TaskStats for layer {self.layer!r}: TaskMoments carries no "
                "reference weight.  Call `moments.attach_reference(W_ref)` before "
                "`to_task_stats`, or construct TaskStats from `residual_corr(W_ref)` / "
                "`ref_loss(W_ref)` directly."
            )
        ref_loss = float(self.ref_loss(self.W_ref))
        budget = float(budget_frac) * max(ref_loss, float(floor))
        values: Dict[str, Any] = {
            "task_id": int(task_id),
            "layer": self.layer,
            "W_ref": np.array(self.W_ref, dtype=np.float64, copy=True),
            "G": self.residual_corr(self.W_ref),
            "sketch": self.sketch,
            "ref_loss": ref_loss,
            "n": int(self.n),
            "budget": budget,
            "budget_frac": float(budget_frac),
            "floor": float(floor),
            "mean": self.mean.copy(),
            "cross": self.cross.copy(),
            "mean_yy": float(self.mean_yy),
            "storage_dtype": self.storage_dtype,
        }
        allowed, required = _constructor_info(cls)
        if allowed is None:  # pragma: no cover - exotic TaskStats class
            return cls(**values)
        kwargs = {name: value for name, value in values.items() if name in allowed}
        missing = set(required) - set(kwargs)
        if missing:
            raise TypeError(
                f"TaskStats ({cls.__module__}.{cls.__name__}) requires field(s) {sorted(missing)} "
                "that TaskMoments cannot provide; update the adapter in "
                "fable/deploy/adapt/moments.py:to_task_stats"
            )
        return cls(**kwargs)

    # -- accounting ---------------------------------------------------------------
    def nbytes(self) -> int:
        """Bytes held by the serialisable summary (float64 moments + sketch as stored)."""
        total = int(self.mean.nbytes) + int(self.cross.nbytes) + 8 + 8
        if self.W_ref is not None:
            total += int(self.W_ref.nbytes)
        return total + _sketch_nbytes(self.sketch)

    def sketch_nbytes(self) -> int:
        """Bytes of the spectral sketch alone (``U``, ``lam``, trace) as stored."""
        return _sketch_nbytes(self.sketch)

    # -- serialisation -------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe summary; ``from_dict`` restores it bit-for-bit in float64."""
        return {
            "layer": self.layer,
            "mean": _json_safe(self.mean),
            "sketch": _sketch_to_dict(self.sketch),
            "cross": _json_safe(self.cross),
            "mean_yy": float(self.mean_yy),
            "n": int(self.n),
            "storage_dtype": self.storage_dtype,
            "W_ref": None if self.W_ref is None else _json_safe(self.W_ref),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TaskMoments":
        """Inverse of :meth:`to_dict` (requires the certify sketch class)."""
        W_ref = raw.get("W_ref")
        return cls(
            layer=str(raw["layer"]),
            mean=np.asarray(raw["mean"], dtype=np.float64),
            sketch=_sketch_from_dict(raw["sketch"]),
            cross=np.asarray(raw["cross"], dtype=np.float64),
            mean_yy=float(raw["mean_yy"]),
            n=int(raw["n"]),
            storage_dtype=str(raw.get("storage_dtype", "float64")),
            W_ref=None if W_ref is None else np.asarray(W_ref, dtype=np.float64),
        )

    def __repr__(self) -> str:  # keep arrays out of logs
        return (
            f"TaskMoments(layer={self.layer!r}, n={self.n}, d={self.dim}, m={self.target_dim}, "
            f"k={self.rank}, trace={self.trace:.6g}, residual_mass={self.residual_mass:.3g}, "
            f"storage={self.storage_dtype})"
        )


# --------------------------------------------------------------------------------------
# Data-free mean loss
# --------------------------------------------------------------------------------------
def mean_loss_from_moments(W: np.ndarray, moments: TaskMoments) -> float:
    """``E||W h - y||^2`` from the task moments, without any stored sample.

    ``= tr(W Sigma W^T) - 2 <W, E[h y^T]> + E||y||^2``.  The retained sketch is
    used exactly and the discarded mass is charged isotropically
    (``residual_mass / d`` per direction), so this matches the dense loss to
    floating-point precision when the sketch is exact.

    Parameters
    ----------
    W:
        ``(m, d)`` weight matrix of the linear layer.
    moments:
        A :class:`TaskMoments` (or any object exposing ``mean``, ``cross``,
        ``mean_yy``, ``sketch``).
    """
    W = np.asarray(W, dtype=np.float64)
    cross = np.asarray(moments.cross, dtype=np.float64)
    mean = np.asarray(moments.mean, dtype=np.float64).reshape(-1)
    expected = (cross.shape[1], mean.shape[0])
    if W.shape != expected:
        hint = ""
        if W.shape == cross.shape:
            hint = (
                " (note: `cross` is E[h y^T] of shape (d, m); W must be (m, d) -- "
                "did you pass cross.T by mistake?)"
            )
        raise ValueError(f"W must be {expected} (m, d), got {W.shape}{hint}")
    sketch = moments.sketch
    U = _sketch_U(sketch)
    lam = _sketch_lam(sketch)
    if U.shape[0] != expected[1] or lam.shape[0] != U.shape[1]:
        raise ValueError(
            f"sketch shape {U.shape}/{lam.shape} is inconsistent with W {W.shape}"
        )
    WU = W @ U                       # (m, k)
    quadratic = float(np.sum((WU * WU) * lam[None, :]))
    residual = _sketch_residual_mass(sketch)
    if residual > 0.0:
        quadratic += residual * float(np.sum(W * W)) / expected[1]
    # <W, E[y h^T]> = sum_ij W_ij cross[j, i] = <W, cross^T>: the cross term of
    # E||W h - y||^2.  ``cross`` is stored as E[h y^T] (d, m).
    linear = float(np.sum(W * cross.T))
    return float(quadratic - 2.0 * linear + float(moments.mean_yy))


# --------------------------------------------------------------------------------------
# Streaming accumulator
# --------------------------------------------------------------------------------------
class MomentAccumulator:
    """Memory-bounded streaming accumulator of per-task action-head moments.

    Feed batches of labelled samples ``(h (n, d), y (n, m))``; at the end of a task,
    :meth:`finalize` freezes them into a :class:`TaskMoments`.  Memory is
    ``O(d * projection_rank + d * m)`` and independent of the number of samples:
    the d x d input covariance is never formed (128 MiB at ``d = 4096``); only the
    randomized projection of :class:`~fable.certify.sketch.SpectrumFitter` plus the
    exact ``cross`` moment (``d x m``, 1.75 MiB at ``d=4096, m=56``) and the exact
    ``mean`` (32 KiB) are kept.  See the module docstring for the full table.

    Accumulation is in float64.  Every sum is additive, so ``n`` updates in any
    chunking produce the same moments up to floating-point associativity.

    Parameters
    ----------
    dim:
        ``d``, the input width of the adapted layer.
    target_dim:
        ``m``, the (already flattened) action/target dimension.
    projection_rank:
        Randomized range-finder rank handed to
        ``SpectrumFitter(dim, projection_rank, seed)`` (128 in the deployment
        config).  Must be >= the spectral rank requested by ``finalize``.
    seed:
        Seed of the randomized projection (reproducible certificates).
    storage_dtype:
        ``"float16" | "float32" | "float64"`` -- precision the final sketch is
        stored in; all arithmetic is float64.
    """

    def __init__(
        self,
        dim: int,
        target_dim: int,
        projection_rank: int = 128,
        seed: int = 0,
        storage_dtype: str = "float64",
    ) -> None:
        self.dim = int(dim)
        self.target_dim = int(target_dim)
        self.projection_rank = int(projection_rank)
        self.seed = int(seed)
        self.storage_dtype = _validate_storage_dtype(storage_dtype)
        if self.dim <= 0 or self.target_dim <= 0:
            raise ValueError(f"dim and target_dim must be positive, got {dim}, {target_dim}")
        if self.projection_rank <= 0:
            raise ValueError(f"projection_rank must be positive, got {projection_rank}")
        self._n = 0
        self._sum_h = np.zeros(self.dim, dtype=np.float64)          # sum h
        self._sum_hy = np.zeros((self.dim, self.target_dim), dtype=np.float64)  # sum h y^T
        self._sum_hh = 0.0                                          # sum ||h||^2 (trace numerator)
        self._sum_yy = 0.0                                          # sum ||y||^2
        self._fitter = None

    # -- lifecycle ----------------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of samples accumulated so far."""
        return self._n

    @property
    def trace(self) -> float:
        """Running ``E[||h||^2]`` (exact trace of the empirical covariance)."""
        return self._sum_hh / self._n if self._n else 0.0

    def _ensure_fitter(self):
        if self._fitter is None:
            cls = _spectrum_fitter_cls()
            try:
                self._fitter = cls(self.dim, self.projection_rank, self.seed)
            except TypeError:  # pragma: no cover - keyword-only constructor variant
                self._fitter = cls(
                    dim=self.dim, projection_rank=self.projection_rank, seed=self.seed
                )
        return self._fitter

    # -- accumulation --------------------------------------------------------------
    def update(self, features: np.ndarray, targets: np.ndarray) -> None:
        """Accumulate one batch of labelled samples.

        Parameters
        ----------
        features:
            ``h``, shape ``(n, d)`` (a single ``(d,)`` sample is accepted).
        targets:
            ``y``, shape ``(n, m)`` or ``(n, chunk, dim)`` -- the latter is flattened
            to ``(n, chunk * dim)``.  The caller must pass the targets **already
            flattened** to the action-head width it declared as ``target_dim``; this
            method only reshapes trailing axes and then asserts the total against
            ``target_dim``.

        Raises
        ------
        ValueError
            On shape mismatch, non-finite values, or empty/negative batch sizes.
            The accumulator is not modified when validation fails.
        """
        X = np.asarray(features)
        Y = np.asarray(targets)
        if X.dtype.kind not in "fiu" or Y.dtype.kind not in "fiu":
            raise ValueError(f"features and targets must be numeric, got {X.dtype}, {Y.dtype}")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(
                f"features must be (n, {self.dim}) (or ({self.dim},)), got {X.shape}"
            )
        if Y.ndim == 1:
            Y = Y.reshape(1, -1)
        elif Y.ndim > 2:
            Y = Y.reshape(Y.shape[0], -1)
        if Y.ndim != 2:
            raise ValueError(f"targets must be (n, m) or (n, chunk, dim), got {Y.shape}")
        if Y.shape[1] != self.target_dim:
            raise ValueError(
                f"targets have flattened width {Y.shape[1]} but target_dim={self.target_dim}; "
                "pass targets pre-flattened to (n, target_dim)"
            )
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"features and targets disagree on batch size: {X.shape[0]} vs {Y.shape[0]}"
            )
        n = int(X.shape[0])
        if n == 0:
            return
        # Validate finiteness before mutating any state, in bounded chunks.
        for start in range(0, n, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, n)
            if not np.all(np.isfinite(X[start:stop])):
                bad = start + int(np.argwhere(~np.isfinite(X[start:stop]))[0][0])
                raise ValueError(f"features contain a non-finite value at batch row {bad}")
            if not np.all(np.isfinite(Y[start:stop])):
                bad = start + int(np.argwhere(~np.isfinite(Y[start:stop]))[0][0])
                raise ValueError(f"targets contain a non-finite value at batch row {bad}")
        fitter = self._ensure_fitter()  # resolve before mutating: clean failure on import error
        for start in range(0, n, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, n)
            xc = np.asarray(X[start:stop], dtype=np.float64)
            yc = np.asarray(Y[start:stop], dtype=np.float64)
            fitter.update(xc)
            self._sum_h += xc.sum(axis=0)
            self._sum_hy += xc.T @ yc
            self._sum_hh += float(np.einsum("ij,ij->", xc, xc))
            self._sum_yy += float(np.einsum("ij,ij->", yc, yc))
        self._n += n

    # -- finalisation --------------------------------------------------------------
    def finalize(self, layer: str, rank: int) -> TaskMoments:
        """Freeze the accumulator into a :class:`TaskMoments` for ``layer``.

        The requested ``rank`` is clamped to ``min(rank, dim, projection_rank)`` (the
        certify fitter clamps identically, and a rank-k sketch cannot exceed the
        ambient dimension), so ``moments.rank`` can be smaller than requested for a
        low-dimensional toy policy.

        Does **not** mutate the accumulator (the moment sums are only read and the
        fitter's ``finalize`` is required to be pure), so the same accumulator can be
        finalised repeatedly -- for example for a per-layer sweep or an audit.
        Call :meth:`reset` to start the next task.
        """
        if self._n <= 0:
            raise ValueError(f"cannot finalize layer {layer!r}: accumulator has no samples (n == 0)")
        rank = int(rank)
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        # A randomized range finder cannot return more eigenpairs than its projection
        # rank, and a rank-k sketch cannot exceed the ambient dimension; clamp exactly
        # as SpectrumFitter does instead of failing a deployment whose toy feature
        # width is smaller than the configured sketch_rank.
        effective_rank = min(rank, self.dim, self.projection_rank)
        fitter = self._ensure_fitter()
        finalize_fn = fitter.finalize
        try:
            params = inspect.signature(finalize_fn).parameters
            accepts_dtype = "storage_dtype" in params
        except (TypeError, ValueError):  # pragma: no cover - exotic callable
            accepts_dtype = False
        sketch = (
            finalize_fn(effective_rank, storage_dtype=self.storage_dtype)
            if accepts_dtype
            else finalize_fn(effective_rank)
        )
        # Validate the sketch contract (dims + the exact trace) before publishing.
        U = _sketch_U(sketch)
        lam = _sketch_lam(sketch)
        if U.shape[0] != self.dim:
            raise ValueError(
                f"fitter returned a sketch with {U.shape[0]} rows, expected dim={self.dim}"
            )
        if lam.shape[0] != effective_rank:
            raise ValueError(
                f"fitter returned {lam.shape[0]} eigenvalues for effective rank="
                f"{effective_rank} (requested {rank})"
            )
        trace_direct = self._sum_hh / self._n
        trace_sketch = _sketch_trace(sketch)
        if not math.isfinite(trace_sketch) or abs(trace_sketch - trace_direct) > 1e-6 * max(
            abs(trace_direct), abs(trace_sketch), 1.0
        ):
            raise ValueError(
                "SpectrumFitter.finalize returned Trace(Sigma) = "
                f"{trace_sketch!r}, but the exact accumulator trace is {trace_direct!r}; "
                "the certificate requires an EXACT trace of E[h h^T]"
            )
        return TaskMoments(
            layer=str(layer),
            mean=self._sum_h / self._n,
            sketch=sketch,
            cross=self._sum_hy / self._n,
            mean_yy=self._sum_yy / self._n,
            n=self._n,
            storage_dtype=self.storage_dtype,
        )

    def reset(self) -> None:
        """Drop all accumulated state (the fitter is re-created on the next update)."""
        self._n = 0
        self._sum_h = np.zeros(self.dim, dtype=np.float64)
        self._sum_hy = np.zeros((self.dim, self.target_dim), dtype=np.float64)
        self._sum_hh = 0.0
        self._sum_yy = 0.0
        self._fitter = None

    # -- serialisation -------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe checkpoint of the accumulator.

        Includes the exact moment sums and, when the fitter supports state
        serialisation, the fitter state.  The *durable* certificate unit is
        :meth:`TaskMoments.to_dict`; an accumulator checkpoint is only needed to
        resume a partially observed task, which requires the fitter's
        ``to_dict``/``from_dict``.
        """
        fitter_state = None
        if self._fitter is not None:
            to_dict = getattr(self._fitter, "to_dict", None)
            if callable(to_dict):
                fitter_state = _json_safe(to_dict())
        return {
            "version": 1,
            "dim": self.dim,
            "target_dim": self.target_dim,
            "projection_rank": self.projection_rank,
            "seed": self.seed,
            "storage_dtype": self.storage_dtype,
            "n": self._n,
            "sum_h": _json_safe(self._sum_h),
            "sum_hy": _json_safe(self._sum_hy),
            "sum_hh": float(self._sum_hh),
            "sum_yy": float(self._sum_yy),
            "fitter": fitter_state,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MomentAccumulator":
        """Inverse of :meth:`to_dict`; requires the fitter's serialisation support."""
        acc = cls(
            dim=int(raw["dim"]),
            target_dim=int(raw["target_dim"]),
            projection_rank=int(raw.get("projection_rank", 128)),
            seed=int(raw.get("seed", 0)),
            storage_dtype=str(raw.get("storage_dtype", "float64")),
        )
        acc._sum_h = np.asarray(raw["sum_h"], dtype=np.float64).reshape(acc.dim)
        acc._sum_hy = np.asarray(raw["sum_hy"], dtype=np.float64).reshape(acc.dim, acc.target_dim)
        acc._sum_hh = float(raw["sum_hh"])
        acc._sum_yy = float(raw["sum_yy"])
        acc._n = int(raw["n"])
        state = raw.get("fitter")
        if state is not None:
            fitter_cls = _spectrum_fitter_cls()
            restored = None
            for method in ("from_dict", "from_state_dict"):
                loader = getattr(fitter_cls, method, None)
                if callable(loader):
                    try:
                        restored = loader(state)
                        break
                    except TypeError:  # pragma: no cover - different signature
                        continue
            if restored is None:
                restored = fitter_cls(acc.dim, acc.projection_rank, acc.seed)
                for method in ("load_dict", "load_state_dict", "set_state_dict"):
                    loader = getattr(restored, method, None)
                    if callable(loader):
                        loader(state)
                        break
                else:  # pragma: no cover - depends on the fitter implementation
                    raise ValueError(
                        f"{fitter_cls.__name__} exposes no state loader (from_dict / "
                        "from_state_dict / load_state_dict); cannot restore the "
                        "streaming accumulator"
                    )
            acc._fitter = restored
        elif acc._n > 0:
            raise ValueError(
                "accumulator checkpoint contains samples but no SpectrumFitter state; "
                "the certify fitter must expose to_dict()/from_dict() for accumulator "
                "checkpointing.  The durable certificate unit is TaskMoments.to_dict()."
            )
        return acc

    def __repr__(self) -> str:
        return (
            f"MomentAccumulator(dim={self.dim}, target_dim={self.target_dim}, n={self._n}, "
            f"projection_rank={self.projection_rank}, storage={self.storage_dtype})"
        )
