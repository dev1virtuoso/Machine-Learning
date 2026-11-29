"""Dimensional Probing Benchmark (report Algorithm 2).

Given frozen latents ``z``, log-force labels ``s = ln F``, episode ids and the
learned dimension direction ``u``, report:

* ``R2_log`` / ``MAE_log`` of a ridge probe (grouped CV, held-out episodes);
* **dimension selectivity** ``R2(u^T z) / R2_log`` -- near 1 means the scalar
  projection along ``u`` carries the magnitude information, the signature of a
  low-dimensional dimensional code;
* a permutation-test p-value and an episode-bootstrap confidence interval;
* the probe slope on ``u^T z`` (1 under ideal PDL).
"""
from __future__ import annotations

import numpy as np

from pdl_openarm.eval.probe import (
    RidgeProbe,
    bootstrap_ci,
    fit_probe,
    group_kfold_splits,
    mae,
    permutation_pvalue,
    r2_score,
)


def _cv_metrics(z: np.ndarray, s: np.ndarray, groups: np.ndarray, alpha: float = 1.0) -> dict:
    scores, maes, slopes = [], [], []
    for train, test in group_kfold_splits(groups):
        probe = RidgeProbe(alpha=alpha).fit(z[train], s[train])
        pred = probe.predict(z[test])
        scores.append(r2_score(s[test], pred))
        maes.append(mae(s[test], pred))
        if len(pred) > 2 and np.std(pred) > 1e-9:
            slopes.append(float(np.polyfit(pred, s[test], 1)[0]))
    return {
        "r2": float(np.mean(scores)),
        "mae": float(np.mean(maes)),
        "slope": float(np.mean(slopes)) if slopes else float("nan"),
    }


def dimensional_probing_benchmark(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    u: np.ndarray | None = None,
    n_permutations: int = 100,
    n_bootstrap: int = 500,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    seed: int = 0,
) -> dict:
    z = np.asarray(z, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups)
    mask = s > np.log(1.0)          # only frames in contact carry a magnitude
    z, s, groups = z[mask], s[mask], groups[mask]

    probe, alpha = fit_probe(z, s, groups, alphas=alphas)
    full = _cv_metrics(z, s, groups, alpha=alpha)

    projection = None if u is None else z @ np.asarray(u, dtype=np.float64).reshape(-1)
    selectivity = float("nan")
    proj_metrics = {}
    if projection is not None:
        proj_metrics = _cv_metrics(projection[:, None], s, groups)
        if np.isfinite(proj_metrics["r2"]) and abs(full["r2"]) > 1e-9:
            selectivity = float(proj_metrics["r2"] / full["r2"])

    perm = permutation_pvalue(z, s, groups, full["r2"], n_permutations=n_permutations, seed=seed)
    boot = bootstrap_ci(z, s, groups, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha)
    return {
        "r2_log": full["r2"],
        "mae_log": full["mae"],
        "slope": full["slope"],
        "r2_projection": proj_metrics.get("r2", float("nan")),
        "selectivity": selectivity,
        "alpha": alpha,
        "p_value": perm["p_value"],
        "null_mean": perm["null_mean"],
        "null_p95": perm["null_p95"],
        "ci_lo": boot["lo"],
        "ci_hi": boot["hi"],
        "n_frames": int(len(s)),
        "n_episodes": int(len(np.unique(groups))),
    }


def cross_prediction_matrix(
    projections: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> dict:
    """Orthogonality score across several dimension directions (Algorithm 2, step 6).

    ``projections`` is ``(N, m)`` (one scalar projection per direction) and
    ``labels`` is ``(N, m)`` (log-magnitude per quantity).  ``M_ij`` is the R^2
    of direction ``j`` predicting quantity ``i``; the orthogonality score is one
    minus the mean off-diagonal.
    """
    n_dims = projections.shape[1]
    matrix = np.full((n_dims, n_dims), np.nan)
    for i in range(n_dims):
        for j in range(n_dims):
            scores = []
            for train, test in group_kfold_splits(groups):
                probe = RidgeProbe(alpha=1.0).fit(projections[train, j:j + 1], labels[train, i])
                scores.append(r2_score(labels[test, i], probe.predict(projections[test, j:j + 1])))
            matrix[i, j] = float(np.mean(scores))
    off = matrix[~np.eye(n_dims, dtype=bool)]
    return {"matrix": matrix.tolist(), "orthogonality": float(1.0 - np.nanmean(off))}


def context_calibrated_probe(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    u: np.ndarray | None = None,
    contexts: np.ndarray | None = None,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> dict:
    """Pooled probe after removing each context's (episode-level) offset.

    Within-template pairs constrain ``u^T z`` only up to an additive constant per
    context: two episodes of the same template differ only by force, but nothing
    in a within-template pair constrains ``u^T z_c`` for the *context* ``z_c``.
    A deployment observes one context at a time, so the honest secondary metric
    removes that per-context constant (a label-free operation: it uses only the
    representation and the *template* id, never the force labels) and then asks
    how well the residual encodes ``ln F``.
    """
    from pdl_openarm.eval.probe import fit_probe, group_kfold_splits, mae, r2_score

    z = np.asarray(z, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups)
    keep = s > np.log(1.0)
    z, s, groups = z[keep], s[keep], groups[keep]

    ctx = np.asarray(contexts if contexts is not None else groups)
    centred = z.copy()
    for g in np.unique(ctx):
        rows = ctx == g
        centred[rows] -= centred[rows].mean(axis=0)
    if u is not None:
        proj = (z @ np.asarray(u).reshape(-1))
        centred_proj = proj.copy()
        for g in np.unique(ctx):
            rows = ctx == g
            centred_proj[rows] -= centred_proj[rows].mean()
        centred_proj = centred_proj.reshape(-1, 1)
    else:
        centred_proj = None
    probe, alpha = fit_probe(centred, s, groups, alphas=alphas)
    scores = []
    for train, test in group_kfold_splits(groups):
        p = type(probe)(alpha=alpha).fit(centred[train], s[train])
        scores.append(r2_score(s[test], p.predict(centred[test])))
    out = {"r2_log": float(np.mean(scores)), "alpha": alpha}
    if centred_proj is not None:
        probe_p, alpha_p = fit_probe(centred_proj, s, groups, alphas=alphas)
        scores_p = []
        for train, test in group_kfold_splits(groups):
            p = type(probe_p)(alpha=alpha_p).fit(centred_proj[train], s[train])
            scores_p.append(r2_score(s[test], p.predict(centred_proj[test])))
        out["r2_projection"] = float(np.mean(scores_p))
        out["selectivity"] = float(out["r2_projection"] / out["r2_log"]) if abs(out["r2_log"]) > 1e-9 else float("nan")
    return out
