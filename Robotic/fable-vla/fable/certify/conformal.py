"""Conformal quantiles for the deployment certificate: ACI and split conformal.

The analytic tier of the certificate bounds the forgetting of the *registered* task
distribution.  Two things it cannot see: feature drift, and the fact that the
sketch's residual charge is a model-relative quantity.  This module supplies the
second tier -- a distribution-free correction calibrated on the deployment stream.

What is guaranteed
------------------
* **Split conformal** (static).  Given ``n`` exchangeable calibration residuals and
  a target miscoverage ``alpha``, the quantile

      q = the ceil((n+1)(1-alpha))-th smallest residual (clipped to [1, n]),

  satisfies ``P(y_new <= q) >= 1 - alpha`` for a fresh exchangeable point,
  *without any distributional assumption*.  For small ``n`` the finite-sample
  correction is what buys the guarantee: the plain empirical ``1-alpha`` quantile
  is optimistic (it has the ``(n+1)(1-alpha)/n`` form only asymptotically).
* **ACI** (adaptive, Gibbs & Candès).  With scores ``s_t`` and miscoverage
  indicator ``err_t = 1[s_t > q_t]``, the update ``q_{t+1} = q_t + gamma (err_t -
  alpha)`` (clipped at 0) yields **long-run** miscoverage ``-> alpha`` along the
  stream, even when the score distribution drifts.  The update is a contraction on
  the quantile, so it adapts at rate ``gamma`` per observation.

Sign / convention
-----------------
``score`` is an **error magnitude** (here: the residual of the certificate's
prediction against a measured loss change).  Larger score = worse coverage.  ``q`` is
the ``(1-alpha)`` quantile of the score, so the certified bound is ``pred + q`` (and
``q`` grows when ``err = 1``).  Two equivalent input conventions are accepted:

* a non-negative one-sided shortfall ``max(0, measured - pred)`` (only
  under-prediction can violate an upper bound), or
* a signed residual ``measured - pred``, which is converted to ``|residual|``
  internally (**two-sided** error).  Two-sided coverage of ``|residual|`` implies
  one-sided coverage of the positive residual, so this is the conservative choice and
  it is what a caller with a signed residual stream should pass.  A signed stream is
  explicitly *not* a valid input under the one-sided interpretation (the ACI would
  saturate at ``q = 0`` and report meaningless coverage), which is why the
  conversion is done here instead of being left to the caller.

What is explicitly NOT claimed
------------------------------
* Split conformal is marginal, not conditional: it covers a *fresh* exchangeable
  point on average, not every query, and it is void if the calibration and test
  points are not exchangeable (i.e. if the deployment distribution drifts between
  calibration and use).
* ACI gives **asymptotic long-run** coverage, not finite-sample or per-sample
  validity.  Its guarantee is "the fraction of miscovered steps tends to ``alpha``",
  and it can be arbitrarily wrong for a finite window, for too small ``gamma``, or
  when the scores are adversarial (no lower bound on adaptation speed).
* Neither method gives a *deterministic per-decision* guarantee, and neither
  certifies that the model's prediction is meaningful -- they only cover the
  measured residual distribution.
* Labels are needed: the residual is only observable after the outcome is measured.
  The certificate's ``stale`` status is the mechanism that refuses to certify when
  labels have stopped arriving.
* A quantile above the task budget is not useful; the certificate refuses it
  (``max_quantile_frac``) rather than pretending the bound holds.

Implementation notes
--------------------
Pure numpy/stdlib and float64.  No global RNG state is used (none is needed).
``ConformalState.updated_ns`` is monotonic nanoseconds; staleness and its inflation
are *reported*, not silently applied, by :meth:`ConformalState.q_effective`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

__all__ = ["ConformalState", "AdaptiveConformal", "SplitConformal"]

_EPS = 1e-12


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------
@dataclass
class ConformalState:
    """Snapshot of the conformal calibrator at one point of the stream.

    ``q`` is the **raw** ACI quantile (never pre-inflated); :meth:`q_effective`
    applies the configured staleness inflation, so inflation is counted in exactly
    one place.  ``coverage`` is the empirical coverage of the retained residuals at
    the current ``q`` (``mean(r <= q)``), and ``status`` is ``"uncalibrated"`` (fewer
    than ``min_residuals`` observations), ``"calibrated"`` or ``"stale"``.
    """

    alpha: float
    gamma: float
    q: float
    n: int
    coverage: float
    residuals: List[float]
    updated_ns: int
    status: str

    def __post_init__(self) -> None:
        alpha = float(self.alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        gamma = float(self.gamma)
        if not np.isfinite(gamma) or gamma < 0.0:
            raise ValueError("gamma must be finite and >= 0")
        q = float(self.q)
        if not np.isfinite(q):
            raise ValueError("q must be finite")
        status = str(self.status)
        if status not in {"uncalibrated", "calibrated", "stale"}:
            raise ValueError(f"unknown conformal status {status!r}")
        residuals = [float(v) for v in self.residuals]
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "q", max(q, 0.0))
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "coverage", float(self.coverage))
        object.__setattr__(self, "residuals", residuals)
        object.__setattr__(self, "updated_ns", int(self.updated_ns))
        object.__setattr__(self, "status", status)

    # -- derived quantities ------------------------------------------------------------
    def q_effective(self, staleness_ms: float = 0.0, now_ns: int = 0, inflate_per_stale: float = 0.0) -> float:
        """Staleness-inflated quantile ``q * (1 + inflate_per_stale * intervals)``.

        ``staleness_ms`` is the *length of one staleness interval* (the deployment's
        ``ConformalConfig.staleness_ms``); the age is derived from
        ``now_ns - updated_ns``.  Without timestamps the quantile is returned
        unchanged.  A zero quantile cannot be inflated multiplicatively; in that case
        the analytic bound is the only protection -- documented, not hidden.
        """
        q = max(float(self.q), 0.0)
        inflate = float(max(inflate_per_stale, 0.0))
        age_ms = 0.0
        staleness_ms = float(staleness_ms)
        if now_ns > 0 and self.updated_ns > 0 and now_ns > self.updated_ns:
            age_ms = float(now_ns - self.updated_ns) / 1e6
        if inflate <= 0.0 or staleness_ms <= 0.0 or age_ms <= 0.0:
            return float(q)
        intervals = age_ms / max(staleness_ms, _EPS)
        return float(q * (1.0 + inflate * intervals))

    def to_dict(self) -> Dict[str, object]:
        return {
            "alpha": float(self.alpha),
            "gamma": float(self.gamma),
            "q": float(self.q),
            "n": int(self.n),
            "coverage": float(self.coverage),
            "residuals": [float(v) for v in self.residuals],
            "updated_ns": int(self.updated_ns),
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "ConformalState":
        return cls(
            alpha=float(raw["alpha"]),
            gamma=float(raw["gamma"]),
            q=float(raw["q"]),
            n=int(raw.get("n", 0)),
            coverage=float(raw.get("coverage", 0.0)),
            residuals=list(raw.get("residuals", [])),
            updated_ns=int(raw.get("updated_ns", 0)),
            status=str(raw.get("status", "uncalibrated")),
        )


# --------------------------------------------------------------------------------------
# ACI
# --------------------------------------------------------------------------------------
class AdaptiveConformal:
    """Adaptive conformal inference (Gibbs & Candès, 2021) on a scalar score stream.

    ``update(score)`` performs one ACI step and returns the new quantile.  A
    persistent instance is expected across deployment cycles (the worker keeps one);
    :meth:`state` snapshots it for the certificate and :meth:`reset` clears it.

    The instance is deterministic: the only state is ``(q, residuals, n,
    updated_ns)`` and no RNG is involved.
    """

    def __init__(
        self,
        alpha: float,
        gamma: float,
        window: int = 200,
        min_residuals: int = 30,
        initial: float = 0.0,
    ) -> None:
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma < 0.0:
            raise ValueError("gamma must be finite and >= 0")
        window = int(window)
        if window < 1:
            raise ValueError("window must be >= 1")
        min_residuals = int(min_residuals)
        if min_residuals < 0:
            raise ValueError("min_residuals must be >= 0")
        initial = float(initial)
        if not np.isfinite(initial) or initial < 0.0:
            raise ValueError("initial quantile must be finite and >= 0")
        self.alpha = alpha
        self.gamma = gamma
        self.window = window
        self.min_residuals = min_residuals
        self.q = float(initial)
        self.n = 0
        self.residuals: List[float] = []
        self.updated_ns = 0

    # -- streaming ---------------------------------------------------------------------
    def update(self, score: float, now_ns: int = 0) -> float:
        """One ACI step: ``q <- max(0, q + gamma * (1[|score| > q] - alpha))``.

        Signed residuals are accepted and converted to their magnitude (two-sided
        coverage); a non-negative shortfall is unchanged by the conversion.
        """
        score = float(score)
        if not np.isfinite(score):
            raise ValueError("score must be finite")
        score = abs(score)
        err = 1.0 if score > self.q else 0.0
        self.q = max(0.0, float(self.q) + self.gamma * (err - self.alpha))
        self.residuals.append(score)
        if len(self.residuals) > self.window:
            del self.residuals[0 : len(self.residuals) - self.window]
        self.n += 1
        if now_ns > 0:
            self.updated_ns = int(now_ns)
        return float(self.q)

    def reset(self) -> None:
        self.q = 0.0
        self.n = 0
        self.residuals = []
        self.updated_ns = 0

    # -- snapshot ----------------------------------------------------------------------
    def state(self, now_ns: int = 0, staleness_ms: float = 0.0, inflate_per_stale: float = 0.0) -> ConformalState:
        """Freeze the calibrator into a :class:`ConformalState`.

        ``q`` is stored **raw**; ``staleness_ms`` only decides whether the state is
        ``"stale"`` and ``inflate_per_stale`` is accepted so the deployment config
        can be forwarded unchanged -- the inflation itself is applied by
        :meth:`ConformalState.q_effective`, in one place, to avoid double counting.
        """
        if self.residuals:
            coverage = float(np.mean([r <= self.q for r in self.residuals]))
        else:
            coverage = 0.0
        status = "uncalibrated" if self.n < self.min_residuals else "calibrated"
        if status == "calibrated" and now_ns > 0 and self.updated_ns > 0 and staleness_ms > 0:
            age_ms = float(now_ns - self.updated_ns) / 1e6
            if age_ms > float(staleness_ms):
                status = "stale"
        return ConformalState(
            alpha=self.alpha,
            gamma=self.gamma,
            q=float(self.q),
            n=int(self.n),
            coverage=coverage,
            residuals=list(self.residuals),
            updated_ns=int(self.updated_ns if self.updated_ns else now_ns),
            status=status,
        )


# --------------------------------------------------------------------------------------
# Split conformal
# --------------------------------------------------------------------------------------
class SplitConformal:
    """Static split-conformal quantile with the finite-sample correction.

    ``calibrate(residuals)`` returns ``q`` = the ``ceil((n+1)(1-alpha))``-th smallest
    residual (1-based, clipped into ``[1, n]``).  This is the standard
    distribution-free ``(1-alpha)`` upper quantile: for a fresh exchangeable score,
    ``P(score <= q) >= 1 - alpha``.  ``coverage(scores)`` reports the empirical
    fraction of scores that ``q`` covers.

    The instance remembers ``(alpha, q, n)`` so the calibration can be reported; it
    does not adapt (use :class:`AdaptiveConformal` for that).
    """

    def __init__(self, alpha: float) -> None:
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q = 0.0
        self.n = 0
        self.residuals: List[float] = []

    def calibrate(self, residuals: Sequence[float]) -> float:
        """Finite-sample-corrected ``(1-alpha)`` quantile of the residual magnitudes.

        Signed residuals are converted to ``|residual|`` so the calibration matches
        the ACI convention (two-sided coverage); non-negative inputs are unchanged.
        """
        values = np.asarray([abs(float(r)) for r in residuals], dtype=np.float64).reshape(-1)
        if values.size == 0:
            self.q = 0.0
            self.n = 0
            self.residuals = []
            return 0.0
        if not np.all(np.isfinite(values)):
            raise ValueError("residuals must be finite")
        values = np.sort(values)
        n = int(values.size)
        # ceil((n+1)(1-alpha)) with a small tolerance so exact integers are not bumped
        # up by floating point (e.g. n=9, alpha=0.1 -> exactly 9).
        raw = (n + 1) * (1.0 - self.alpha)
        rank = int(np.ceil(raw - 1e-12))
        rank = int(min(max(rank, 1), n))
        self.q = float(values[rank - 1])
        self.n = n
        self.residuals = [float(v) for v in values]
        return self.q

    def coverage(self, scores: Sequence[float]) -> float:
        """Empirical fraction of the score magnitudes at or below the quantile."""
        values = np.asarray([abs(float(v)) for v in scores], dtype=np.float64).reshape(-1)
        if values.size == 0:
            return 1.0
        return float(np.mean(values <= self.q))
