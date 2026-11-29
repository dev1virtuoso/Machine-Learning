"""Ridge probing utilities (report Algorithm 2, steps 3-7).

All splits are **grouped by episode**: frames of the same episode are strongly
correlated, so a frame-level split would leak information and inflate R^2.
"""
from __future__ import annotations

import numpy as np


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


class RidgeProbe:
    """Linear probe ``s_hat = w^T z + b`` with standardised inputs."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def _prep(self, z: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.scale is not None
        return (z - self.mean) / self.scale

    def fit(self, z: np.ndarray, s: np.ndarray) -> "RidgeProbe":
        z = np.asarray(z, dtype=np.float64)
        s = np.asarray(s, dtype=np.float64)
        self.mean = z.mean(axis=0)
        std = z.std(axis=0)
        # floor the scale relative to the typical feature scale: a latent
        # dimension that is (nearly) constant in the fit set would otherwise
        # blow up the standardisation and produce absurd predictions on held-out
        # data (observed: R^2 = -123 on a collapsed representation)
        floor = 1e-2 * float(np.mean(std)) + 1e-8
        self.scale = np.maximum(std, floor)
        zz = self._prep(z)
        w = ridge_fit(zz, s, self.alpha)
        # ridge_fit fits with an intercept appended; map the weights back to the
        # original latent coordinates: s = z @ scaled_w + b
        self.w = w[:-1]
        self.scaled_w = self.w / self.scale
        self.b = float(w[-1] - self.mean @ self.scaled_w)
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return z @ self.scaled_w + self.b

    def coef(self) -> np.ndarray:
        """Weights in the *original* latent coordinates (for direction init)."""
        return np.asarray(self.scaled_w, dtype=np.float64)


def ridge_fit(z: np.ndarray, s: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Closed-form ridge with an intercept (intercept not penalised)."""
    z = np.asarray(z, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    design = np.concatenate([z, np.ones((len(z), 1))], axis=1)
    gram = design.T @ design
    reg = alpha * np.eye(gram.shape[0])
    reg[-1, -1] = 0.0
    return np.linalg.solve(gram + reg, design.T @ s)


def group_kfold_splits(groups: np.ndarray, n_folds: int = 4, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold split whose folds never share an episode."""
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique)
    folds = np.array_split(order, max(2, min(n_folds, len(unique))))
    splits = []
    for fold in folds:
        test = np.isin(groups, fold)
        splits.append((np.where(~test)[0], np.where(test)[0]))
    return splits


def select_alpha(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    n_folds: int = 4,
) -> float:
    """Pick the ridge strength by grouped cross-validation."""
    splits = group_kfold_splits(groups, n_folds=n_folds)
    scores = []
    for alpha in alphas:
        fold_r2 = []
        for train, test in splits:
            probe = RidgeProbe(alpha=alpha).fit(z[train], s[train])
            fold_r2.append(r2_score(s[test], probe.predict(z[test])))
        scores.append(float(np.mean(fold_r2)))
    return float(alphas[int(np.argmax(scores))])


def ridge_probe_r2(z: np.ndarray, s: np.ndarray, n_folds: int = 3) -> float:
    """Convenience grouped-CV R^2 with episodes approximated by contiguous blocks."""
    groups = np.arange(len(z)) // max(len(z) // max(n_folds, 2), 1)
    splits = group_kfold_splits(groups, n_folds=n_folds)
    scores = []
    for train, test in splits:
        probe = RidgeProbe(alpha=1.0).fit(z[train], s[train])
        scores.append(r2_score(s[test], probe.predict(z[test])))
    return float(np.mean(scores))


def fit_probe(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> tuple[RidgeProbe, float]:
    alpha = select_alpha(z, s, groups, alphas=alphas)
    return RidgeProbe(alpha=alpha).fit(z, s), alpha


def permutation_pvalue(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    observed_r2: float,
    n_permutations: int = 100,
    seed: int = 0,
) -> dict:
    """Label-shuffling test: how often does a shuffled probe reach ``observed_r2``?"""
    rng = np.random.default_rng(seed)
    hits = 0
    values = []
    splits = group_kfold_splits(groups)
    for _ in range(n_permutations):
        perm = rng.permutation(len(s))
        s_perm = s[perm]
        scores = []
        for train, test in splits:
            probe = RidgeProbe(alpha=1.0).fit(z[train], s_perm[train])
            scores.append(r2_score(s_perm[test], probe.predict(z[test])))
        value = float(np.mean(scores))
        values.append(value)
        hits += int(value >= observed_r2)
    return {
        "p_value": (hits + 1) / (n_permutations + 1),
        "null_mean": float(np.mean(values)),
        "null_p95": float(np.quantile(values, 0.95)),
        "n_permutations": n_permutations,
    }


def bootstrap_ci(
    z: np.ndarray,
    s: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 0,
    alpha: float = 1.0,
    n_folds: int = 6,
) -> dict:
    """Confidence interval of the *same* estimator the benchmark reports.

    The point estimate is the mean over grouped K-folds, so the interval is a
    bootstrap over those held-out fold scores.  (An earlier version drew a
    different kind of split, which produced intervals inconsistent with the
    point estimate -- see docs/09 "known pitfalls".)
    """
    rng = np.random.default_rng(seed)
    folds = group_kfold_splits(groups, n_folds=n_folds, seed=seed + 1)
    scores = []
    for train, test in folds:
        probe = RidgeProbe(alpha=alpha).fit(z[train], s[train])
        scores.append(r2_score(s[test], probe.predict(z[test])))
    scores = np.asarray(scores, dtype=float)
    if len(scores) < 2:
        return {"lo": float("nan"), "hi": float("nan"), "median": float("nan")}
    draws = rng.choice(scores, size=(max(n_bootstrap, 50), len(scores)), replace=True).mean(axis=1)
    return {
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
        "median": float(np.median(draws)),
    }
