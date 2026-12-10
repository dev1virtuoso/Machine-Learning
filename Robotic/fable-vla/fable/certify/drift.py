"""Deployment feature-drift monitor for the frozen action head's input.

The certificate is exact for the *registered* feature distribution.  On a robot the
input features ``h`` of the adapted layer drift (new objects, lighting, gripper
payload, different camera pose).  This module measures that drift from a bounded
stream and turns it into a three-level alarm.  It is the deployment detector, not a
theorem: it tells the certificate *when to stop trusting* its analytic bound.

What is guaranteed
------------------
Given the registered summary (:class:`RegisteredStats`, frozen at task registration)
and a live sliding window of ``window`` feature vectors, the monitor computes, in a
**fixed seeded random projection** ``R (d, r)`` (``O(d r)`` memory, no ``d^2``):

* ``mean_shift = ||mu' - mu|| / max(||mu||, eps)``           -- relative mean shift;
* ``cov_shift = ||M' - M||_F / max(||M||_F, eps)``          -- relative shift of the
  projected second moment ``M = R^T Sigma R`` (exact for the live/registered
  windows, no estimator error beyond the projection itself);
* ``subspace_angle_deg`` -- mean principal angle between the top-``SUBSPACE_TOP_K``
  eigenvectors of the live and registered projected covariances;
* ``trace_ratio = tr(Sigma') / tr(Sigma)`` -- live/registered feature energy;
* ``cusum`` -- two-sided CUSUM on ``cov_shift`` **in units of the configured
  ``cov_shift_warn`` threshold**, which makes the dimensionless ``cusum_slack`` /
  ``cusum_threshold`` settings of :class:`~fable.deploy.config.DriftConfig` meaningful.

The level (``ok`` / ``warn`` / ``alarm``) is a deterministic function of the
configured thresholds, so the same report is reproducible from stored telemetry.

Assumptions
-----------
* The registered snapshot and the live window are measured in the **same** seeded
  random projection ``R`` (in practice: the same :class:`FeatureMonitor` instance).
* The live sliding window is representative of the current deployment distribution;
  a single window cannot distinguish a slow ramp from noise (that is what the CUSUM
  is for).
* Features are finite and of the declared ``dim``; statistics are uncentred.
* Thresholds in ``DriftConfig`` correspond to the deployment's tolerated drift.

What is explicitly NOT claimed
------------------------------
* The random projection preserves *relative geometry* only approximately; the
  projected statistics are a lossy summary, not a test with a calibrated
  false-positive rate.  With ``r`` proportional to ``d`` the projection is a random
  subspace of the full space; a drift that is orthogonal to that subspace (or a
  covariance change invisible in ``M``) can be missed.  Drift detection is a
  *monitor*, not a certificate.
* The statistics are scale-free relative quantities: a task whose feature mean or
  covariance is near zero has unstable ratios (guarded by ``eps``, documented
  below), and absolute feature energy is only visible through ``trace_ratio``.
* The CUSUM is a standard two-sided cumulative-sum detector with the configured
  slack; its run length properties are not characterised here and no false-alarm
  rate is claimed.
* ``level="ok"`` does **not** mean "no drift"; it means "no configured threshold was
  exceeded on this window".  Conversely ``level="alarm"`` does not by itself prove
  that the bound is violated -- it only means the registered summary should not be
  trusted without the conformal correction.

Conventions
-----------
All feature statistics are **uncentred** (``Sigma = E[h h^T]``), matching the
forgetting identity.  Time is not used by this module.  ``R`` is derived from
``(seed, dim, projection_rank)`` with ``np.random.default_rng``; registration and
live query must therefore use a monitor built with the same ``seed`` (in practice:
the same monitor object), because the registered statistics live in ``R``-coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .sketch import _random_orthonormal

__all__ = ["RegisteredStats", "DriftReport", "FeatureMonitor", "Cusum"]

#: Number of leading projected eigenvectors compared by ``subspace_angle_deg``.
SUBSPACE_TOP_K = 4

_EPS = 1e-12


# --------------------------------------------------------------------------------------
# CUSUM
# --------------------------------------------------------------------------------------
class Cusum:
    """Two-sided CUSUM detector on a scalar statistic.

    ``g+_{t+1} = max(0, g+_t + value_t - slack)`` and symmetrically for ``g-``;
    :meth:`update` returns ``max(g+, g-)``.  For a non-negative statistic (the drift
    monitor feeds ``cov_shift``) only the positive side can fire, but keeping both
    sides makes the detector usable for signed residuals too.

    ``slack`` is the dead-zone per observation and ``threshold`` the decision
    boundary; the monitor scales both to the units documented in the module
    docstring before construction.
    """

    def __init__(self, slack: float, threshold: float) -> None:
        slack = float(slack)
        threshold = float(threshold)
        if not np.isfinite(slack) or slack < 0.0:
            raise ValueError("cusum slack must be finite and >= 0")
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("cusum threshold must be finite and > 0")
        self.slack = slack
        self.threshold = threshold
        self.g_plus = 0.0
        self.g_minus = 0.0

    def update(self, value: float) -> float:
        """Absorb one observation and return the current two-sided statistic."""
        value = float(value)
        if not np.isfinite(value):
            # A non-finite statistic must never be silently accumulated.
            return float(max(self.g_plus, self.g_minus))
        self.g_plus = max(0.0, self.g_plus + value - self.slack)
        self.g_minus = max(0.0, self.g_minus - value - self.slack)
        return float(max(self.g_plus, self.g_minus))

    def reset(self) -> None:
        self.g_plus = 0.0
        self.g_minus = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "slack": float(self.slack),
            "threshold": float(self.threshold),
            "g_plus": float(self.g_plus),
            "g_minus": float(self.g_minus),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "Cusum":
        cusum = cls(slack=float(raw["slack"]), threshold=float(raw["threshold"]))
        cusum.g_plus = float(raw.get("g_plus", 0.0))
        cusum.g_minus = float(raw.get("g_minus", 0.0))
        return cusum


# --------------------------------------------------------------------------------------
# Registered snapshot
# --------------------------------------------------------------------------------------
@dataclass
class RegisteredStats:
    """Registration-time feature summary, frozen with the certificate.

    ``projected = R^T Sigma R`` is an ``(r, r)`` PSD matrix in the monitor's fixed
    projection coordinates; ``mean`` is the uncentred ``E[h]`` and ``trace`` the
    exact ``tr(Sigma)``.
    """

    layer: str
    mean: np.ndarray
    trace: float
    projected: np.ndarray
    n: int

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        projected = np.asarray(self.projected, dtype=np.float64)
        if projected.ndim != 2 or projected.shape[0] != projected.shape[1]:
            raise ValueError(f"projected must be square, got {projected.shape}")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(projected)):
            raise ValueError("RegisteredStats contains non-finite values")
        trace = float(self.trace)
        if not np.isfinite(trace) or trace < 0.0:
            raise ValueError("trace must be finite and >= 0")
        object.__setattr__(self, "layer", str(self.layer))
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "projected", 0.5 * (projected + projected.T))
        object.__setattr__(self, "trace", trace)
        object.__setattr__(self, "n", int(self.n))

    @property
    def projection_rank(self) -> int:
        return int(self.projected.shape[0])

    def to_dict(self) -> Dict[str, object]:
        return {
            "layer": self.layer,
            "mean": [float(v) for v in self.mean.tolist()],
            "trace": float(self.trace),
            "projected": [[float(v) for v in row] for row in self.projected.tolist()],
            "n": int(self.n),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "RegisteredStats":
        return cls(
            layer=str(raw["layer"]),
            mean=np.asarray(raw["mean"], dtype=np.float64),
            trace=float(raw["trace"]),
            projected=np.asarray(raw["projected"], dtype=np.float64),
            n=int(raw.get("n", 0)),
        )


# --------------------------------------------------------------------------------------
# Drift report
# --------------------------------------------------------------------------------------
@dataclass
class DriftReport:
    """One drift verdict over a live window, measured against a registered snapshot.

    ``level`` is ``"ok"``, ``"warn"`` or ``"alarm"``.  ``reason`` names the statistics
    that crossed a threshold (or the reason a report could not be computed), so a
    stored report is self-explaining.
    """

    mean_shift: float
    cov_shift: float
    subspace_angle_deg: float
    trace_ratio: float
    cusum: float
    level: str
    n_live: int
    n_registered: int
    layer: str = ""
    reason: str = ""

    LEVELS = ("ok", "warn", "alarm")

    def __post_init__(self) -> None:
        level = str(self.level)
        if level not in self.LEVELS:
            raise ValueError(f"level must be one of {self.LEVELS}, got {level!r}")
        object.__setattr__(self, "level", level)
        for name in ("mean_shift", "cov_shift", "subspace_angle_deg", "trace_ratio", "cusum"):
            value = float(getattr(self, name))
            object.__setattr__(self, name, value)
        object.__setattr__(self, "n_live", int(self.n_live))
        object.__setattr__(self, "n_registered", int(self.n_registered))
        object.__setattr__(self, "layer", str(self.layer))
        object.__setattr__(self, "reason", str(self.reason))

    @property
    def is_alarm(self) -> bool:
        return self.level == "alarm"

    @property
    def needs_attention(self) -> bool:
        return self.level != "ok"

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean_shift": float(self.mean_shift),
            "cov_shift": float(self.cov_shift),
            "subspace_angle_deg": float(self.subspace_angle_deg),
            "trace_ratio": float(self.trace_ratio),
            "cusum": float(self.cusum),
            "level": self.level,
            "n_live": int(self.n_live),
            "n_registered": int(self.n_registered),
            "layer": self.layer,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "DriftReport":
        return cls(
            mean_shift=float(raw["mean_shift"]),
            cov_shift=float(raw["cov_shift"]),
            subspace_angle_deg=float(raw["subspace_angle_deg"]),
            trace_ratio=float(raw["trace_ratio"]),
            cusum=float(raw["cusum"]),
            level=str(raw["level"]),
            n_live=int(raw["n_live"]),
            n_registered=int(raw["n_registered"]),
            layer=str(raw.get("layer", "")),
            reason=str(raw.get("reason", "")),
        )


# --------------------------------------------------------------------------------------
# Monitor
# --------------------------------------------------------------------------------------
class FeatureMonitor:
    """Sliding-window drift monitor with ``O(window * (d + r))`` memory.

    Memory is bounded and contains no ``d x d`` object: the window stores the raw
    features ``(window, d)`` (needed for the exact live mean) and their projection
    ``(window, r)`` (needed for the exact projected covariance).  For the deployment
    default ``window = 256`` and ``r = 128`` at ``d = 4096`` that is ~8.6 MB per
    monitored layer -- versus 128 MB for one dense covariance.
    """

    def __init__(self, dim: int, projection_rank: int, seed: int = 0, window: int = 256) -> None:
        dim = int(dim)
        projection_rank = int(projection_rank)
        window = int(window)
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if projection_rank < 1:
            raise ValueError("projection_rank must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        self.dim = dim
        self.projection_rank = int(min(projection_rank, dim))
        self.seed = int(seed)
        self.window = window
        self._R = _random_orthonormal(dim, self.projection_rank, self.seed)
        self._buf_h = np.zeros((window, dim), dtype=np.float64)
        self._buf_z = np.zeros((window, self.projection_rank), dtype=np.float64)
        self._count = 0
        self._pos = 0
        self._total = 0
        self._cusum: Optional[Cusum] = None

    # -- streaming ---------------------------------------------------------------------
    def update(self, features: np.ndarray) -> None:
        """Feed one batch of features ``(n, d)`` (or a single ``(d,)`` vector)."""
        F = np.asarray(features, dtype=np.float64)
        if F.ndim == 1:
            if F.size != self.dim:
                raise ValueError(f"features have shape {F.shape}, monitor dim is {self.dim}")
            F = F.reshape(1, self.dim)
        elif F.ndim != 2:
            raise ValueError(f"features must be (n, {self.dim}), got {F.shape}")
        if F.shape[1] != self.dim:
            raise ValueError(f"features have {F.shape[1]} columns, monitor dim is {self.dim}")
        n = int(F.shape[0])
        if n == 0:
            return
        if not np.all(np.isfinite(F)):
            raise ValueError("features contain non-finite values")
        z = F @ self._R
        self._total += n
        if n >= self.window:
            self._buf_h[:] = F[-self.window :]
            self._buf_z[:] = z[-self.window :]
            self._count = self.window
            self._pos = 0
            return
        idx = (self._pos + np.arange(n)) % self.window
        self._buf_h[idx] = F
        self._buf_z[idx] = z
        self._pos = int((self._pos + n) % self.window)
        self._count = int(min(self._count + n, self.window))

    def reset(self) -> None:
        self._buf_h[:] = 0.0
        self._buf_z[:] = 0.0
        self._count = 0
        self._pos = 0
        self._total = 0
        if self._cusum is not None:
            self._cusum.reset()

    # -- snapshots ---------------------------------------------------------------------
    @property
    def n_live(self) -> int:
        return int(self._count)

    @property
    def n_total(self) -> int:
        return int(self._total)

    def _window_stats(self):
        count = self._count
        if count == 0:
            return None
        H = self._buf_h[:count]
        Z = self._buf_z[:count]
        mean = H.mean(axis=0)
        trace = float(np.sum(H * H) / count)
        projected = (Z.T @ Z) / count
        return mean, trace, 0.5 * (projected + projected.T)

    def registered_stats(self, layer: str = "") -> RegisteredStats:
        """Snapshot the live window as the registration reference for ``layer``.

        Call this immediately after feeding the registration data of a task.  On an
        empty window the snapshot is all-zero with ``n = 0``; :meth:`report` treats
        such a snapshot as unusable and warns instead of silently comparing to zeros.
        """
        stats = self._window_stats()
        if stats is None:
            return RegisteredStats(
                layer=str(layer),
                mean=np.zeros(self.dim),
                trace=0.0,
                projected=np.zeros((self.projection_rank, self.projection_rank)),
                n=0,
            )
        mean, trace, projected = stats
        return RegisteredStats(
            layer=str(layer), mean=mean, trace=trace, projected=projected, n=int(self._count)
        )

    # -- report ------------------------------------------------------------------------
    def report(self, registered: RegisteredStats, cfg) -> DriftReport:
        """Compare the live window with ``registered`` and grade the drift."""
        if not isinstance(registered, RegisteredStats):
            raise TypeError("registered must be a RegisteredStats")
        if registered.mean.shape[0] != self.dim:
            raise ValueError(
                f"registered mean has {registered.mean.shape[0]} dims, monitor dim is {self.dim}"
            )
        if registered.projection_rank != self.projection_rank:
            raise ValueError(
                f"registered projection rank {registered.projection_rank} != monitor "
                f"rank {self.projection_rank}; re-register with a matching monitor"
            )
        live = self._window_stats()
        if live is None:
            return DriftReport(
                mean_shift=0.0,
                cov_shift=0.0,
                subspace_angle_deg=0.0,
                trace_ratio=0.0,
                cusum=float(self._cusum_stat()),
                level="ok",
                n_live=0,
                n_registered=int(registered.n),
                layer=registered.layer,
                reason="empty live window",
            )
        if registered.n <= 0 or registered.trace <= _EPS:
            # Nothing meaningful to compare against; never silently alarm on zeros.
            return DriftReport(
                mean_shift=0.0,
                cov_shift=0.0,
                subspace_angle_deg=0.0,
                trace_ratio=0.0,
                cusum=float(self._cusum_stat()),
                level="warn",
                n_live=int(self._count),
                n_registered=int(registered.n),
                layer=registered.layer,
                reason="registered statistics are empty (register after feeding data)",
            )
        mean, trace, projected = live
        mean_shift = float(
            np.linalg.norm(mean - registered.mean) / max(float(np.linalg.norm(registered.mean)), _EPS)
        )
        m_norm = float(np.linalg.norm(projected, ord="fro"))
        reg_norm = float(np.linalg.norm(registered.projected, ord="fro"))
        cov_shift = float(np.linalg.norm(projected - registered.projected, ord="fro") / max(reg_norm, _EPS))
        trace_ratio = float(trace / max(registered.trace, _EPS))
        angle = _subspace_angle_deg(projected, registered.projected)
        cusum = self._update_cusum(cov_shift, cfg)

        warn = float(getattr(cfg, "cov_shift_warn", 0.2))
        n_units = cov_shift / max(warn, _EPS)
        mean_warn = float(getattr(cfg, "mean_shift_warn", 0.25))
        mean_alarm = float(getattr(cfg, "mean_shift_alarm", 0.5))
        cov_warn = float(getattr(cfg, "cov_shift_warn", 0.2))
        cov_alarm = float(getattr(cfg, "cov_shift_alarm", 0.5))
        cusum_thr = float(getattr(cfg, "cusum_threshold", 8.0))
        reasons: List[str] = []
        alarm = False
        warn_hit = False
        if mean_shift >= mean_alarm:
            alarm = True
            reasons.append(f"mean_shift {mean_shift:.3g} >= alarm {mean_alarm:g}")
        elif mean_shift >= mean_warn:
            warn_hit = True
            reasons.append(f"mean_shift {mean_shift:.3g} >= warn {mean_warn:g}")
        if cov_shift >= cov_alarm:
            alarm = True
            reasons.append(f"cov_shift {cov_shift:.3g} >= alarm {cov_alarm:g}")
        elif cov_shift >= cov_warn:
            warn_hit = True
            reasons.append(f"cov_shift {cov_shift:.3g} >= warn {cov_warn:g}")
        if cusum >= cusum_thr:
            alarm = True
            reasons.append(f"cusum {cusum:.3g} >= {cusum_thr:g} ({n_units:.3g} warn-units)")
        elif cusum >= 0.5 * cusum_thr:
            warn_hit = True
            reasons.append(f"cusum {cusum:.3g} >= {0.5 * cusum_thr:g}")
        level = "alarm" if alarm else ("warn" if warn_hit else "ok")
        return DriftReport(
            mean_shift=mean_shift,
            cov_shift=cov_shift,
            subspace_angle_deg=angle,
            trace_ratio=trace_ratio,
            cusum=float(cusum),
            level=level,
            n_live=int(self._count),
            n_registered=int(registered.n),
            layer=registered.layer,
            reason="; ".join(reasons) if reasons else "within thresholds",
        )

    # -- internal ----------------------------------------------------------------------
    def _cusum_for(self, cfg) -> Cusum:
        warn = float(getattr(cfg, "cov_shift_warn", 0.2))
        slack = float(getattr(cfg, "cusum_slack", 0.5))
        threshold = float(getattr(cfg, "cusum_threshold", 8.0))
        if self._cusum is None:
            self._cusum = Cusum(slack=slack, threshold=threshold)
        return self._cusum

    def _update_cusum(self, cov_shift: float, cfg) -> float:
        cusum = self._cusum_for(cfg)
        warn = float(getattr(cfg, "cov_shift_warn", 0.2))
        return cusum.update(cov_shift / max(warn, _EPS))

    def _cusum_stat(self) -> float:
        return 0.0 if self._cusum is None else float(max(self._cusum.g_plus, self._cusum.g_minus))


def _subspace_angle_deg(A: np.ndarray, B: np.ndarray, top_k: int = SUBSPACE_TOP_K) -> float:
    """Mean principal angle (degrees) between the top-``k`` eigenvectors of A and B."""
    A = 0.5 * (np.asarray(A, dtype=np.float64) + np.asarray(A, dtype=np.float64).T)
    B = 0.5 * (np.asarray(B, dtype=np.float64) + np.asarray(B, dtype=np.float64).T)
    r = int(A.shape[0])
    k = int(min(top_k, r))
    if k <= 0:
        return 0.0
    try:
        lam_a, Ua = np.linalg.eigh(A)
        lam_b, Ub = np.linalg.eigh(B)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return 0.0
    order_a = np.argsort(lam_a)[::-1][:k]
    order_b = np.argsort(lam_b)[::-1][:k]
    if float(np.max(lam_a[order_a])) <= _EPS * max(float(np.max(np.abs(lam_a))), 1.0):
        return 0.0
    if float(np.max(lam_b[order_b])) <= _EPS * max(float(np.max(np.abs(lam_b))), 1.0):
        return 0.0
    Ua = Ua[:, order_a]
    Ub = Ub[:, order_b]
    s = np.clip(np.linalg.svd(Ua.T @ Ub, compute_uv=False), -1.0, 1.0)
    return float(np.degrees(np.mean(np.arccos(s))))
