"""Zero-shot magnitude extrapolation (report Algorithm 3).

Fit the probe on in-range forces and evaluate above the training range.  Under
ideal PDL a probe trained in range extrapolates with slope ~1 and a small
``Delta_ext = MAE_out - MAE_in``; a representation that is "log-compressive but
saturating" shows a breakpoint and a large gap.
"""
from __future__ import annotations

import numpy as np

from pdl_openarm.eval.probe import RidgeProbe, mae, r2_score


def piecewise_fit(x: np.ndarray, y: np.ndarray, n_segments: int = 2) -> dict:
    """Least-squares piecewise-linear fit with one breakpoint (n_segments=2)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if n_segments < 2 or len(x) < 8:
        slope, intercept = np.polyfit(x, y, 1)
        return {"breakpoint": None, "slopes": [float(slope)], "intercepts": [float(intercept)],
                "rmse": float(np.sqrt(np.mean((y - (slope * x + intercept)) ** 2)))}
    order = np.argsort(x)
    x, y = x[order], y[order]
    candidates = np.quantile(x, np.linspace(0.25, 0.75, 21))
    best = None
    for bp in candidates:
        left = x <= bp
        right = ~left
        if left.sum() < 4 or right.sum() < 4:
            continue
        m1, b1 = np.polyfit(x[left], y[left], 1)
        m2, b2 = np.polyfit(x[right], y[right], 1)
        pred = np.where(left, m1 * x + b1, m2 * x + b2)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, float(bp), float(m1), float(b1), float(m2), float(b2))
    if best is None:
        slope, intercept = np.polyfit(x, y, 1)
        return {"breakpoint": None, "slopes": [float(slope)], "intercepts": [float(intercept)],
                "rmse": float(np.sqrt(np.mean((y - (slope * x + intercept)) ** 2)))}
    rmse, bp, m1, b1, m2, b2 = best
    return {"breakpoint": bp, "slopes": [m1, m2], "intercepts": [b1, b2], "rmse": rmse}


def zero_shot_extrapolation(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    u: np.ndarray | None = None,
    in_range_max: float = 22.0,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> dict:
    """Fit on ``F <= in_range_max`` and evaluate on both regimes."""
    from pdl_openarm.eval.probe import select_alpha

    z = np.asarray(z, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups)
    force = np.exp(s)
    keep = force > 1.0
    z, s, groups, force = z[keep], s[keep], groups[keep], force[keep]

    in_range = force <= in_range_max
    if in_range.sum() < 10 or (~in_range).sum() < 5:
        return {"error": "not enough frames in one of the regimes",
                "n_in": int(in_range.sum()), "n_out": int((~in_range).sum())}

    alpha = select_alpha(z[in_range], s[in_range], groups[in_range], alphas=alphas)
    probe = RidgeProbe(alpha=alpha).fit(z[in_range], s[in_range])

    pred_in = probe.predict(z[in_range])
    pred_out = probe.predict(z[~in_range])
    r2_in = r2_score(s[in_range], pred_in)
    r2_out = r2_score(s[~in_range], pred_out)
    mae_in = mae(s[in_range], pred_in)
    mae_out = mae(s[~in_range], pred_out)

    slope_in = float(np.polyfit(pred_in, s[in_range], 1)[0]) if np.std(pred_in) > 1e-9 else float("nan")
    slope_out = float(np.polyfit(pred_out, s[~in_range], 1)[0]) if np.std(pred_out) > 1e-9 else float("nan")

    # projection-based (direction-only) extrapolation, no probe capacity
    result = {
        "r2_in": r2_in,
        "r2_out": r2_out,
        "mae_in": mae_in,
        "mae_out": mae_out,
        "delta_ext": mae_out - mae_in,
        "slope_in": slope_in,
        "slope_out": slope_out,
        "alpha": alpha,
        "n_in": int(in_range.sum()),
        "n_out": int((~in_range).sum()),
        "in_range_max": in_range_max,
        "breakpoint_analysis": {},
    }
    if u is not None:
        proj = (z @ np.asarray(u).reshape(-1)).reshape(-1, 1)
        proj_probe = RidgeProbe(alpha=1.0).fit(proj[in_range], s[in_range])
        p_in, p_out = proj_probe.predict(proj[in_range]), proj_probe.predict(proj[~in_range])
        result["proj"] = {
            "r2_in": r2_score(s[in_range], p_in),
            "r2_out": r2_score(s[~in_range], p_out),
            "mae_in": mae(s[in_range], p_in),
            "mae_out": mae(s[~in_range], p_out),
            "delta_ext": mae(s[~in_range], p_out) - mae(s[in_range], p_in),
            "slope": float(np.polyfit(p_in, s[in_range], 1)[0]) if np.std(p_in) > 1e-9 else float("nan"),
        }
    result["breakpoint_analysis"] = {
        "in": piecewise_fit(pred_in, s[in_range]),
        "out": piecewise_fit(pred_out, s[~in_range]),
    }
    # down-sampled curves so the report can plot predicted vs true log-force
    take_in = np.linspace(0, len(s[in_range]) - 1, min(400, len(s[in_range]))).round().astype(int)
    take_out = np.linspace(0, len(s[~in_range]) - 1, min(200, len(s[~in_range]))).round().astype(int)
    result["curve"] = {
        "s_in": np.round(s[in_range][take_in], 4).tolist(),
        "pred_in": np.round(pred_in[take_in], 4).tolist(),
        "s_out": np.round(s[~in_range][take_out], 4).tolist(),
        "pred_out": np.round(pred_out[take_out], 4).tolist(),
    }
    return result
