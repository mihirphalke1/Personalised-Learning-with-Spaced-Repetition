"""
Cognitive load estimator for the adaptive SRS pipeline.

Produces a scalar load ∈ [0, 1] from three behavioral session signals:

    rt_z          = (rt_ms − concept_median_rt) / concept_iqr_rt
                    Normalized response latency — captures current processing
                    difficulty.  Clipped to [−3, 3].

    log_session_n = log(1 + items_reviewed_in_session)
                    Within-session depth — captures warm-up / fatigue arc.
                    Resets to 0 on each session.reset().

    rolling_error = fraction of last `window` items answered incorrectly
                    Captures recent comprehension breakdown.

Model
-----
    logit = w₀ + w₁·rt_z + w₂·log_session_n + w₃·rolling_error
    load  = σ(logit)

Fitting: logistic regression on (rt_z, log_session_n, rolling_error) →
    P(error) using the full interaction dataset.  This gives weights that
    reflect empirical associations between these signals and actual errors.

    Fitted on ASSISTments data (251,405 interactions, 4,151 students):
        intercept          : −1.34
        w_rt               :  0.17   (slow response → higher load)
        w_session          : −0.05   (session warm-up effect; small)
        w_rolling_error    :  2.25   (dominant predictor)
    AUC-ROC against actual errors: 0.680.

Public API
----------
    estimator = CognitiveLoadEstimator.fit(df)
    estimator.save("results/cognitive_load_estimator.json")

    estimator = CognitiveLoadEstimator.load("results/cognitive_load_estimator.json")

    estimator.reset()                             # start new session
    load = estimator.observe("Fractions", 35_000, correct=1)  # record + get load
    load = estimator.estimate("Fractions", 45_000)            # peek without recording
    state = estimator.session_state()             # inspect current session
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ConceptRTStats:
    """Per-concept RT normalization constants."""
    median_rt_ms: float
    iqr_rt_ms:    float   # clipped to ≥ 1,000 ms


@dataclass
class SessionState:
    """Snapshot of the current within-session accumulator."""
    n_items:            int          # items observed since last reset()
    rolling_error_rate: float        # fraction wrong in last `window` items
    recent_outcomes:    list[int]    # last `window` correct/incorrect flags
    last_load:          float        # load returned by the most recent observe()

    @property
    def log_session_n(self) -> float:
        return math.log1p(self.n_items)


# ─────────────────────────────────────────────────────────────────────────────
# Estimator
# ─────────────────────────────────────────────────────────────────────────────

class CognitiveLoadEstimator:
    """Stateful per-session cognitive load estimator.

    Parameters
    ----------
    weights : array-like, shape (4,)
        Logistic regression coefficients [intercept, w_rt, w_session, w_error].
    concept_stats : dict[str, ConceptRTStats]
        Per-concept RT normalisation constants.
    window : int
        Rolling error window (number of past items to include in error rate).
    """

    FEATURE_NAMES = ["rt_z", "log_session_n", "rolling_error"]

    def __init__(
        self,
        weights:       np.ndarray,
        concept_stats: dict[str, ConceptRTStats],
        window:        int = 5,
    ) -> None:
        self.weights       = np.asarray(weights, dtype=float)   # (4,): intercept + 3 coefs
        self.concept_stats = concept_stats
        self.window        = window
        self._reset_state()

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def fit(
        cls,
        df:     pd.DataFrame,
        window: int   = 5,
        C:      float = 1.0,
    ) -> "CognitiveLoadEstimator":
        """Fit weights from the ASSISTments interaction DataFrame.

        Parameters
        ----------
        df : DataFrame with columns student_id, concept_label,
             timestamp, correct, response_time_ms
        window : int
            Rolling error window size.
        C : float
            Logistic regression inverse regularisation strength.
        """
        logger.info("Building concept RT stats …")
        concept_stats = _build_concept_stats(df)

        logger.info("Engineering features for %d interactions …", len(df))
        df_feat = _build_features(df, concept_stats, window)

        X = df_feat[cls.FEATURE_NAMES].values.astype(float)
        y = (1 - df_feat["correct"].values).astype(int)

        logger.info("Fitting logistic regression (n=%d) …", len(X))
        lr = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        lr.fit(X, y)

        y_prob = lr.predict_proba(X)[:, 1]
        auc    = roc_auc_score(y, y_prob)
        logger.info(
            "Fit complete: intercept=%.4f  coefs=%s  AUC=%.4f",
            lr.intercept_[0], np.round(lr.coef_[0], 4), auc,
        )

        weights = np.concatenate([[lr.intercept_[0]], lr.coef_[0]])
        return cls(weights, concept_stats, window)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save to a JSON file (weights + concept stats)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.weights.tolist(),
            "window":  self.window,
            "concept_stats": {
                label: {"median_rt_ms": s.median_rt_ms, "iqr_rt_ms": s.iqr_rt_ms}
                for label, s in self.concept_stats.items()
            },
        }
        path.write_text(json.dumps(payload, indent=2))
        logger.info("Saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "CognitiveLoadEstimator":
        """Load from a JSON file produced by .save()."""
        payload = json.loads(Path(path).read_text())
        concept_stats = {
            label: ConceptRTStats(**v)
            for label, v in payload["concept_stats"].items()
        }
        return cls(
            weights       = np.array(payload["weights"]),
            concept_stats = concept_stats,
            window        = payload["window"],
        )

    # ── Session management ────────────────────────────────────────────────────

    def reset(self) -> None:
        """Start a new session.  Clears all within-session accumulators."""
        self._reset_state()

    # ── Core API ──────────────────────────────────────────────────────────────

    def observe(
        self,
        concept_label: str,
        rt_ms:         float,
        correct:       int,
    ) -> float:
        """Record one item and return the updated load estimate.

        Parameters
        ----------
        concept_label : str
        rt_ms         : float — response time in milliseconds
        correct       : int   — 1 correct, 0 incorrect

        Returns
        -------
        float — load ∈ [0, 1] after this observation
        """
        load = self._compute_load(concept_label, rt_ms)
        # Update accumulators AFTER computing load so the current item's
        # outcome affects future estimates, not the current one.
        self._session_outcomes.append(int(correct))
        if len(self._session_outcomes) > self.window:
            self._session_outcomes.pop(0)
        self._session_n += 1
        self._last_load = load
        return load

    def estimate(self, concept_label: str, rt_ms: float) -> float:
        """Compute load for (concept_label, rt_ms) without recording the item.

        Useful for look-ahead queries by the RL agent.
        """
        return self._compute_load(concept_label, rt_ms)

    def session_state(self) -> SessionState:
        """Return a snapshot of the current within-session state."""
        n_recent = len(self._session_outcomes)
        error_rate = (
            (n_recent - sum(self._session_outcomes)) / n_recent
            if n_recent > 0 else 0.0
        )
        return SessionState(
            n_items            = self._session_n,
            rolling_error_rate = error_rate,
            recent_outcomes    = list(self._session_outcomes),
            last_load          = self._last_load,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _reset_state(self) -> None:
        self._session_n:        int        = 0
        self._session_outcomes: list[int]  = []   # last `window` correct flags
        self._last_load:        float      = 0.0

    def _rt_z(self, concept_label: str, rt_ms: float) -> float:
        stats = self.concept_stats.get(concept_label)
        if stats is None:
            # Fall back to global default if concept unseen
            return float(np.clip((rt_ms - 21_277.0) / 37_162.0, -3.0, 3.0))
        iqr = max(stats.iqr_rt_ms, 1.0)
        return float(np.clip((rt_ms - stats.median_rt_ms) / iqr, -3.0, 3.0))

    def _rolling_error(self) -> float:
        if not self._session_outcomes:
            return 0.0
        return (len(self._session_outcomes) - sum(self._session_outcomes)) / len(
            self._session_outcomes
        )

    def _compute_load(self, concept_label: str, rt_ms: float) -> float:
        rt_z          = self._rt_z(concept_label, rt_ms)
        log_session_n = math.log1p(self._session_n)
        rolling_error = self._rolling_error()
        features      = np.array([rt_z, log_session_n, rolling_error])
        logit         = self.weights[0] + float(self.weights[1:] @ features)
        return float(1.0 / (1.0 + math.exp(-logit)))


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering (used during fitting only)
# ─────────────────────────────────────────────────────────────────────────────

def _build_concept_stats(df: pd.DataFrame) -> dict[str, ConceptRTStats]:
    grp  = df.groupby("concept_label")["response_time_ms"]
    med  = grp.median()
    q25  = grp.quantile(0.25)
    q75  = grp.quantile(0.75)
    iqr  = (q75 - q25).clip(lower=1_000.0)
    stats: dict[str, ConceptRTStats] = {}
    for label in med.index:
        stats[str(label)] = ConceptRTStats(
            median_rt_ms = float(med[label]),
            iqr_rt_ms    = float(iqr[label]),
        )
    return stats


def _build_features(
    df:            pd.DataFrame,
    concept_stats: dict[str, ConceptRTStats],
    window:        int,
) -> pd.DataFrame:
    """Build (rt_z, log_session_n, rolling_error, correct) for the full dataset."""
    df = df.copy()

    # Concept-relative RT z-score
    df["_median_rt"] = df["concept_label"].map(
        {k: v.median_rt_ms for k, v in concept_stats.items()}
    )
    df["_iqr_rt"] = df["concept_label"].map(
        {k: v.iqr_rt_ms for k, v in concept_stats.items()}
    )
    df["rt_z"] = ((df["response_time_ms"] - df["_median_rt"]) / df["_iqr_rt"]).clip(-3, 3)

    # Per-student sequence position
    df = df.sort_values(["student_id", "timestamp"]).reset_index(drop=True)
    df["_seq_pos"] = df.groupby("student_id").cumcount()
    df["log_session_n"] = np.log1p(df["_seq_pos"])

    # Rolling error rate: fraction wrong in last `window` items (look-back)
    df["_error"] = 1 - df["correct"].astype(int)
    df["rolling_error"] = (
        df.groupby("student_id")["_error"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        .fillna(0.0)
    )

    return df[["rt_z", "log_session_n", "rolling_error", "correct"]]
