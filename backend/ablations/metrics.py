"""
Prediction-axis metric registry.

Seam for Ablation D: the paper's x-axis is AUC only, computed inside
`EvaluationHarness.evaluate`. D needs log-loss, Brier, ECE and a calibration
slope computed from the *same* held-out prediction array, in one pass, so the
metrics cannot drift apart through separate replays.

Every function here takes `(y_true, r_pred)` and returns a float. `compute_all`
returns the whole registry as a dict. Nothing here mutates state or re-runs a
scheduler.

Sign convention: `HIGHER_IS_BETTER` records the direction of each metric. Rank
correlations in Ablation D are computed on the raw metric, and the interpretation
is flipped for the loss-like metrics rather than the numbers being negated.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

_EPS = 1e-12

HIGHER_IS_BETTER: dict[str, bool] = {
    "auc":               True,
    "log_loss":          False,
    "brier":             False,
    "ece_equal_width":   False,
    "ece_equal_mass":    False,
    "calibration_slope": True,   # 1.0 is perfect; see note in calibration_slope
}


def _clip(r: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(r, dtype=float), _EPS, 1.0 - _EPS)


def auc(y_true, r_pred) -> float:
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(r_pred, dtype=float)))


def log_loss_(y_true, r_pred) -> float:
    return float(log_loss(np.asarray(y_true, dtype=int), _clip(r_pred), labels=[0, 1]))


def brier(y_true, r_pred) -> float:
    return float(brier_score_loss(np.asarray(y_true, dtype=int), _clip(r_pred)))


def ece_equal_width(y_true, r_pred, n_bins: int = 15) -> float:
    """Expected calibration error, fixed-width bins on [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    r = _clip(r_pred)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(r, edges[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        total += (m.mean()) * abs(y[m].mean() - r[m].mean())
    return float(total)


def ece_equal_mass(y_true, r_pred, n_bins: int = 15) -> float:
    """Expected calibration error, equal-count bins (quantile edges).

    Included because equal-width ECE is unstable when a method's predictions
    pile up in a narrow band, which several of the panel's schedulers do.
    """
    y = np.asarray(y_true, dtype=float)
    r = _clip(r_pred)
    order = np.argsort(r)
    y, r = y[order], r[order]
    splits = np.array_split(np.arange(len(r)), n_bins)
    total = 0.0
    for s in splits:
        if len(s) == 0:
            continue
        total += (len(s) / len(r)) * abs(y[s].mean() - r[s].mean())
    return float(total)


def calibration_slope(y_true, r_pred) -> float:
    """Slope of a logistic refit of the outcome on the predicted logit.

    1.0 means the predictions are correctly scaled. Below 1 means over-confident
    (predictions too extreme), above 1 means under-confident. This is the
    quantity a scheduler consuming R̂ as a probability actually depends on.
    """
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    r = _clip(r_pred)
    z = np.log(r / (1.0 - r)).reshape(-1, 1)
    if not np.isfinite(z).all() or np.std(z) < _EPS:
        return float("nan")
    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000).fit(z, y)
    return float(lr.coef_[0][0])


REGISTRY = {
    "auc":               auc,
    "log_loss":          log_loss_,
    "brier":             brier,
    "ece_equal_width":   ece_equal_width,
    "ece_equal_mass":    ece_equal_mass,
    "calibration_slope": calibration_slope,
}


def compute_all(y_true, r_pred) -> dict[str, float]:
    """Every registered metric, from one held-out prediction array."""
    y = np.asarray(y_true, dtype=int)
    r = np.asarray(r_pred, dtype=float)
    if len(y) != len(r):
        raise ValueError(f"length mismatch: y={len(y)} r={len(r)}")
    return {name: fn(y, r) for name, fn in REGISTRY.items()}


# ── recalibration arm (Ablation D) ───────────────────────────────────────────

def recalibrate(y_fit, r_fit, r_apply, method: str = "platt") -> np.ndarray:
    """Fit a recalibration map on (y_fit, r_fit) and apply it to r_apply.

    `platt`    logistic regression on the predicted logit (1 parameter + bias)
    `isotonic` monotone non-parametric fit

    Both are monotone in r, so AUC is invariant by construction. That is the
    point: recalibration separates "the ranking is wrong" from "the probabilities
    are mis-scaled".
    """
    y = np.asarray(y_fit, dtype=int)
    rf, ra = _clip(r_fit), _clip(r_apply)
    if method == "platt":
        z = np.log(rf / (1.0 - rf)).reshape(-1, 1)
        za = np.log(ra / (1.0 - ra)).reshape(-1, 1)
        lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000).fit(z, y)
        return lr.predict_proba(za)[:, 1]
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(rf, y)
        return np.asarray(iso.predict(ra), dtype=float)
    raise ValueError(f"unknown recalibration method {method!r}")
