"""
Half-Life Regression (HLR) baseline scheduler.

Reference: Settles & Meeder (2016) "A Trainable Spaced Repetition Model for
Language Learning." ACL 2016.

Feature vector per (student, concept) pair at review time:
    x = [1,  sqrt(n_correct),  sqrt(n_wrong)]

Half-life prediction:
    log2(h) = θ · x   →   h = 2^(θ · x)

Retrievability at elapsed time Δ (days):
    R = 2^(−Δ / h)

Training objective: minimise squared error between predicted R and actual outcome:
    L(θ) = Σ (R_pred − correct)²

Fitted with scipy L-BFGS-B on pairs of consecutive same-concept interactions for
a training cohort.  Pairs with Δ < 1 min (60 s = 0.000694 days) are excluded to
avoid within-session noise dominanting the regression.

Public API
----------
    hlr = HLRScheduler.fit(train_df, min_delta_days=1/1440)
    R   = hlr.retrievability(student_id, concept_label, at_time)
    hlr.update(student_id, concept_label, correct, rt_ms, timestamp)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

_MIN_H = 1e-3   # days — floor on predicted half-life
_MAX_H = 365.0  # days — ceiling


@dataclass(slots=True)
class HLRState:
    n_correct:     int              = 0
    n_wrong:       int              = 0
    last_reviewed: Optional[datetime] = None


class HLRScheduler:
    """HLR scheduler.

    Parameters
    ----------
    theta : array-like, shape (3,)
        Regression weights [bias, w_correct, w_wrong].
    """

    def __init__(self, theta: np.ndarray) -> None:
        self.theta = np.asarray(theta, dtype=float)
        self._states: dict[tuple[int, str], HLRState] = {}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        min_delta_days: float = 1.0 / 1440,   # 1 minute
    ) -> "HLRScheduler":
        """Fit HLR weights from training interactions.

        Parameters
        ----------
        train_df : DataFrame with columns
            student_id, concept_label, timestamp, correct
        min_delta_days : float
            Minimum elapsed time between a pair to be included in training.
        """
        pairs = _build_training_pairs(train_df, min_delta_days)
        if len(pairs) == 0:
            logger.warning("No HLR training pairs; using default theta=[1,0,0].")
            return cls(np.array([1.0, 0.0, 0.0]))

        X      = pairs[["bias", "sqrt_n_correct", "sqrt_n_wrong"]].values.astype(float)
        y      = pairs["correct"].values.astype(float)
        deltas = pairs["delta_days"].values.astype(float)

        def loss(theta: np.ndarray) -> float:
            log2h = X @ theta
            h     = np.clip(np.exp(math.log(2) * log2h), _MIN_H, _MAX_H)
            R     = np.clip(2.0 ** (-deltas / h), 0.0, 1.0)
            return float(np.sum((R - y) ** 2))

        def grad(theta: np.ndarray) -> np.ndarray:
            log2h  = X @ theta
            h      = np.clip(np.exp(math.log(2) * log2h), _MIN_H, _MAX_H)
            R      = np.clip(2.0 ** (-deltas / h), 1e-9, 1.0)
            resid  = R - y
            dR_dh  = R * math.log(2) * (deltas / (h ** 2))
            dh_dt  = h * math.log(2)
            chain  = 2.0 * resid * dR_dh * dh_dt
            return X.T @ chain

        x0  = np.array([0.5, 0.1, -0.1])
        res = minimize(loss, x0, jac=grad, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-10})
        theta_fit = res.x
        logger.info(
            "HLR fit: %d pairs, loss=%.4f, θ=%s",
            len(pairs), res.fun, np.round(theta_fit, 4),
        )
        return cls(theta_fit)

    # ── Core API ──────────────────────────────────────────────────────────────

    def get_state(self, student_id: int, concept_label: str) -> HLRState:
        key = (student_id, concept_label)
        if key not in self._states:
            self._states[key] = HLRState()
        return self._states[key]

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,          # unused but kept for API parity
        timestamp:     str | datetime,
    ) -> HLRState:
        ts    = _parse_ts(timestamp)
        state = self.get_state(student_id, concept_label)
        if correct:
            state.n_correct += 1
        else:
            state.n_wrong += 1
        state.last_reviewed = ts
        return state

    def half_life(self, student_id: int, concept_label: str) -> float:
        """Predicted half-life in days for the current state."""
        state  = self.get_state(student_id, concept_label)
        x      = _features(state)
        log2h  = float(self.theta @ x)
        return float(np.clip(2.0 ** log2h, _MIN_H, _MAX_H))

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time:       str | datetime,
    ) -> float:
        at_time = _parse_ts(at_time)
        state   = self.get_state(student_id, concept_label)
        if state.last_reviewed is None:
            return 0.0
        elapsed = (at_time - state.last_reviewed).total_seconds() / 86_400.0
        if elapsed <= 0.0:
            return 1.0
        h = self.half_life(student_id, concept_label)
        return float(np.clip(2.0 ** (-elapsed / h), 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _features(state: HLRState) -> np.ndarray:
    return np.array([1.0, math.sqrt(state.n_correct), math.sqrt(state.n_wrong)])


def _build_training_pairs(
    df: pd.DataFrame,
    min_delta_days: float,
) -> pd.DataFrame:
    """Extract consecutive same-(student, concept) pairs from the interaction log."""
    df = df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["student_id", "concept_label", "_ts"]).reset_index(drop=True)

    records = []
    for (sid, label), grp in df.groupby(["student_id", "concept_label"], sort=False):
        grp = grp.sort_values("_ts").reset_index(drop=True)
        n_correct = 0
        n_wrong   = 0
        for i, row in grp.iterrows():
            if i > grp.index[0]:
                prev_ts   = grp.loc[i - 1, "_ts"]
                delta_d   = (row["_ts"] - prev_ts).total_seconds() / 86_400.0
                if delta_d >= min_delta_days:
                    records.append({
                        "bias":           1.0,
                        "sqrt_n_correct": math.sqrt(n_correct),
                        "sqrt_n_wrong":   math.sqrt(n_wrong),
                        "delta_days":     delta_d,
                        "correct":        float(row["correct"]),
                    })
            if row["correct"]:
                n_correct += 1
            else:
                n_wrong += 1

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["bias", "sqrt_n_correct", "sqrt_n_wrong", "delta_days", "correct"]
    )


def _parse_ts(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(ts))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
