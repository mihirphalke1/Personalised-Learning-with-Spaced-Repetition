"""
Student memory model for the adaptive SRS research pipeline.

Tracks two latent values per (student, concept_label) pair:

  stability   S  (days)  — half-life of the memory trace.
                           At time t since last review, retrievability is
                           R(t) = exp(-ln2 · t / S), so R = 0.5 at t = S.

  difficulty  D  (0–1)  — student-specific difficulty for this concept.
                           Initialised from the population mean: D₀ = 1 − accuracy.
                           Shifts ±0.04 per interaction with mean reversion.

Join key: concept_label (101 unique values — the graph-node level).
The 136 concept_ids are collapsed to 101 labels before any computation here.

Public API
----------
    model = MemoryModel.from_interactions(df)
    model.update(student_id, concept_label, correct, rt_ms, timestamp)
    model.retrievability(student_id, concept_label, at_time)
    model.all_retrievabilities(student_id, at_time)   -> dict[str, float]
    model.get_state(student_id, concept_label)         -> MemoryState
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_LN2 = math.log(2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class MemoryParams:
    """Hyperparameters for the memory model.  All defaults are motivated by the
    ASSISTments data statistics and standard SRS literature."""

    # ── Initial stability ─────────────────────────────────────────────────
    s0_correct: float   = 2.0    # days — initial S after first *correct* answer
    s0_incorrect: float = 0.3   # days — initial S after first *incorrect* answer

    # ── Stability update (correct answer) ────────────────────────────────
    stability_growth: float     = 2.5   # base multiplier applied to S on correct recall
    spacing_multiplier: float   = 1.0   # weight on (1-R) spacing bonus; total factor
                                        # = 1 + spacing_multiplier*(1-R) ∈ [1, 2]
    d_growth_penalty: float     = 0.30  # difficulty reduces growth: factor = 1 - D*d_growth_penalty

    # ── Response-time effect on stability ────────────────────────────────
    rt_weight: float = 0.15     # weight on z-scored RT; rt_factor = exp(-rt_weight * rt_z)
                                # fast answer (rt_z<0) → rt_factor>1 → stability bonus

    # ── Stability update (incorrect answer) ──────────────────────────────
    stability_decay: float = 0.25   # fraction of S retained after failure

    # ── Stability bounds ─────────────────────────────────────────────────
    s_min: float =   0.1    # minimum achievable stability (days)
    s_max: float = 365.0    # maximum achievable stability (days)

    # ── Difficulty update ─────────────────────────────────────────────────
    d_update_weight: float = 0.08   # magnitude of per-interaction D shift
    d_mean_revert:   float = 0.02   # pull per step toward population-mean difficulty

    # ── Cross-concept memory transfer ─────────────────────────────────────
    transfer_lambda: float = 0.3    # λ: strength of inter-concept stability transfer


@dataclass(slots=True)
class ConceptStats:
    """Population-level statistics for one concept_label.
    Used to initialise (S, D) before any student-specific data exists."""

    concept_label:  str
    mean_accuracy:  float    # across all students and interactions
    median_rt_ms:   float    # median response time (ms) — RT normalisation baseline
    iqr_rt_ms:      float    # interquartile range of RT (ms) — normalisation scale
    n_interactions: int      # total interactions in training data
    n_students:     int      # distinct students

    @property
    def mean_d0(self) -> float:
        """Population-level initial difficulty: D₀ = 1 − mean_accuracy."""
        return float(np.clip(1.0 - self.mean_accuracy, 0.05, 0.95))


@dataclass(slots=True)
class MemoryState:
    """Current memory state for one (student, concept_label) pair."""

    stability:      float              # S in days
    difficulty:     float              # D in [0.05, 0.95]
    last_reviewed:  Optional[datetime] # UTC datetime of last interaction; None = unseen
    n_reviews:      int = 0            # cumulative number of interactions recorded


# ─────────────────────────────────────────────────────────────────────────────
# Core computations (pure functions)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_timestamp(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(ts))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _retrievability(s: float, last_reviewed: Optional[datetime], at_time: datetime) -> float:
    """Exponential forgetting curve: R(t) = exp(−ln2 · t / S).

    Returns 0.0 if the concept has never been reviewed.
    """
    if last_reviewed is None:
        return 0.0
    elapsed_days = (at_time - last_reviewed).total_seconds() / 86_400.0
    if elapsed_days <= 0.0:
        return 1.0
    return math.exp(-_LN2 * elapsed_days / max(s, 1e-9))


def _rt_factor(rt_ms: float, stats: ConceptStats, rt_weight: float) -> float:
    """Normalise RT against the concept's median/IQR and convert to a
    stability multiplier.  Fast correct answers get a bonus; slow ones a penalty."""
    rt_z = (rt_ms - stats.median_rt_ms) / (stats.iqr_rt_ms + 1e-6)
    rt_z = float(np.clip(rt_z, -3.0, 3.0))
    factor = math.exp(-rt_weight * rt_z)
    return float(np.clip(factor, 0.5, 2.0))


def _update_stability(
    s_old: float,
    d: float,
    r: float,
    correct: bool,
    rt_factor: float,
    params: MemoryParams,
) -> float:
    if correct:
        spacing   = 1.0 + params.spacing_multiplier * (1.0 - r)
        d_factor  = 1.0 - d * params.d_growth_penalty
        s_new = s_old * params.stability_growth * spacing * rt_factor * d_factor
    else:
        s_new = s_old * params.stability_decay
    return float(np.clip(s_new, params.s_min, params.s_max))


def _update_difficulty(
    d_old: float,
    correct: bool,
    mean_d0: float,
    params: MemoryParams,
) -> float:
    """Shift difficulty ±d_update_weight/2, with gentle mean reversion toward
    the population mean to prevent extreme drift."""
    error   = 0.5 - float(correct)            # −0.5 on success, +0.5 on failure
    revert  = params.d_mean_revert * (mean_d0 - d_old)
    d_new   = d_old + params.d_update_weight * error + revert
    return float(np.clip(d_new, 0.05, 0.95))


# ─────────────────────────────────────────────────────────────────────────────
# MemoryModel
# ─────────────────────────────────────────────────────────────────────────────

class MemoryModel:
    """Per-student, per-concept memory tracker.

    Parameters
    ----------
    concept_stats : dict[str, ConceptStats]
        Population statistics for each concept_label.  Used for cold-start
        initialisation and RT normalisation.
    params : MemoryParams, optional
        Model hyperparameters.  Defaults are used if None.
    """

    def __init__(
        self,
        concept_stats: dict[str, ConceptStats],
        params: MemoryParams | None = None,
    ) -> None:
        self._stats:         dict[str, ConceptStats]            = concept_stats
        self._params:        MemoryParams                       = params or MemoryParams()
        self._states:        dict[tuple[int, str], MemoryState] = {}
        # Transfer graph — populated via attach_transfer_graph()
        self._emb_norm:          Optional[np.ndarray]    = None   # (N, D) L2-normalised
        self._label_to_idx:      Optional[dict[str, int]] = None
        self._direction_weights: Optional[np.ndarray]    = None  # (N, N) i→j multipliers
        self._sim_matrix:        Optional[np.ndarray]    = None  # (N, N) precomputed sims

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_interactions(
        cls,
        df: pd.DataFrame,
        params: MemoryParams | None = None,
        fit_history: bool = True,
    ) -> "MemoryModel":
        """Build a MemoryModel from the normalised interactions DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Output of the ASSISTments preprocessing pipeline.
            Required columns: student_id, concept_label, correct,
                              response_time_ms, timestamp.
        params : MemoryParams, optional
        fit_history : bool
            If True (default), replay every interaction chronologically so each
            (student, concept) state reflects the full interaction history.
            If False, states remain at their cold-start priors; useful for
            online/streaming experiments.
        """
        concept_stats = _build_concept_stats(df)
        model = cls(concept_stats, params)

        if fit_history:
            logger.info("Fitting memory states from %d interactions …", len(df))
            df_sorted = df.sort_values("timestamp")
            for row in df_sorted.itertuples(index=False):
                model.update(
                    student_id    = int(row.student_id),
                    concept_label = str(row.concept_label),
                    correct       = int(row.correct),
                    rt_ms         = float(row.response_time_ms),
                    timestamp     = str(row.timestamp),
                )
            n_states = len(model._states)
            logger.info("Fit complete: %d (student, concept) states", n_states)

        return model

    # ── Core API ─────────────────────────────────────────────────────────────

    def get_state(self, student_id: int, concept_label: str) -> MemoryState:
        """Return the current (S, D) state, initialising from population priors
        if this (student, concept) pair has never been seen."""
        key = (student_id, concept_label)
        if key not in self._states:
            self._states[key] = self._cold_start(concept_label)
        return self._states[key]

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp:     str | datetime,
    ) -> MemoryState:
        """Record a student interaction and update (S, D) in place.

        Parameters
        ----------
        student_id    : int
        concept_label : str   — must be one of the 101 graph-node labels
        correct       : int   — 1 for correct, 0 for incorrect
        rt_ms         : float — response time in milliseconds
        timestamp     : str | datetime — ISO-8601 or datetime object

        Returns
        -------
        MemoryState — the updated state
        """
        ts     = _parse_timestamp(timestamp)
        state  = self.get_state(student_id, concept_label)
        stats  = self._get_stats(concept_label)
        params = self._params

        # Retrievability at the moment of review.
        r = _retrievability(state.stability, state.last_reviewed, ts)

        # For a concept seen for the very first time, override growth with
        # the initial-stability formula rather than the normal growth rule.
        if state.n_reviews == 0:
            s_new = params.s0_correct if correct else params.s0_incorrect
            # Scale initial stability by difficulty: easy concepts start higher.
            s_new = s_new * max(0.5, 1.0 - stats.mean_d0 * 0.4)
        else:
            rt_f  = _rt_factor(rt_ms, stats, params.rt_weight)
            s_new = _update_stability(state.stability, state.difficulty,
                                      r, bool(correct), rt_f, params)

        d_new = _update_difficulty(state.difficulty, bool(correct),
                                   stats.mean_d0, params)

        # Deltas used for cross-concept transfer
        delta_s = s_new - state.stability
        delta_d = d_new - state.difficulty

        new_state = MemoryState(
            stability     = s_new,
            difficulty    = d_new,
            last_reviewed = ts,
            n_reviews     = state.n_reviews + 1,
        )
        self._states[(student_id, concept_label)] = new_state

        self._propagate_transfer(student_id, concept_label, delta_s, delta_d)

        return new_state

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time:       str | datetime,
    ) -> float:
        """Compute R(t) = exp(−ln2 · t / S) for the elapsed time since last review.

        Returns 0.0 if the concept has never been reviewed by this student.
        """
        at_time = _parse_timestamp(at_time)
        state   = self.get_state(student_id, concept_label)
        return _retrievability(state.stability, state.last_reviewed, at_time)

    def all_retrievabilities(
        self,
        student_id: int,
        at_time:    str | datetime,
    ) -> dict[str, float]:
        """Return {concept_label: R} for every concept the student has seen.

        Concepts never reviewed are not included (their R would be 0.0).
        """
        at_time = _parse_timestamp(at_time)
        result: dict[str, float] = {}
        for (sid, label), state in self._states.items():
            if sid != student_id or state.last_reviewed is None:
                continue
            result[label] = _retrievability(state.stability, state.last_reviewed, at_time)
        return result

    # ── Transfer graph ────────────────────────────────────────────────────────

    def attach_transfer_graph(
        self,
        embeddings:        np.ndarray,
        label_to_idx:      dict[str, int],
        direction_weights: Optional[np.ndarray] = None,
        sim_matrix:        Optional[np.ndarray] = None,
    ) -> None:
        """Attach GAT embeddings to enable cross-concept memory transfer.

        Embeddings are L2-normalised once here so cosine similarity reduces to
        a dot product at query time.  Only concepts already seen by the student
        (last_reviewed is not None) receive transfer — cold-start concepts are
        unaffected.

        direction_weights, if given, is an (N, N) matrix of multipliers in
        [0, 1] applied on top of the cosine similarity for each ordered pair
        (i → j).  An asymmetric matrix (W[i, j] ≠ W[j, i]) makes transfer
        direction-dependent; None (default) keeps transfer symmetric.

        sim_matrix, if given, is an (N, N) precomputed pairwise similarity
        matrix used *instead* of embedding cosine similarity (row i = sims
        from concept i to all others).  This lets the transfer mechanism be
        driven by any similarity source — GAT, random, or a trivial baseline
        such as co-occurrence — without changing the update rule.  embeddings
        is still used to establish dimension/ordering.
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._emb_norm    = (embeddings / (norms + 1e-9)).astype(np.float32)
        self._label_to_idx = dict(label_to_idx)
        self._direction_weights = (
            None if direction_weights is None
            else np.asarray(direction_weights, dtype=np.float32)
        )
        self._sim_matrix = (
            None if sim_matrix is None
            else np.asarray(sim_matrix, dtype=np.float32)
        )

    def _propagate_transfer(
        self,
        student_id:    int,
        concept_label: str,
        delta_s:       float,
        delta_d:       float,
    ) -> None:
        """Propagate a fraction of (delta_s, delta_d) to all related seen concepts.

        For each concept j already seen by this student:
            s_j += λ × max(0, cos(emb_i, emb_j)) × delta_s
            d_j += λ × max(0, cos(emb_i, emb_j)) × delta_d
        """
        if self._emb_norm is None or self._label_to_idx is None:
            return
        if concept_label not in self._label_to_idx:
            return
        lam = self._params.transfer_lambda
        if lam <= 0.0:
            return

        i = self._label_to_idx[concept_label]
        if self._sim_matrix is not None:
            sims = self._sim_matrix[i].astype(float)      # (N,) precomputed sims
        else:
            emb_i = self._emb_norm[i]                     # (D,)
            sims  = (self._emb_norm @ emb_i).astype(float)  # (N,) cosine similarities

        for j_label, j_idx in self._label_to_idx.items():
            if j_label == concept_label:
                continue
            j_key = (student_id, j_label)
            if j_key not in self._states:
                continue
            j_state = self._states[j_key]
            if j_state.last_reviewed is None:
                continue

            w = max(0.0, float(sims[j_idx]))
            if self._direction_weights is not None:
                w *= float(self._direction_weights[i, j_idx])
            if w < 1e-4:
                continue

            j_s_new = float(np.clip(
                j_state.stability + lam * w * delta_s,
                self._params.s_min, self._params.s_max,
            ))
            j_d_new = float(np.clip(
                j_state.difficulty + lam * w * delta_d,
                0.05, 0.95,
            ))
            self._states[j_key] = MemoryState(
                stability     = j_s_new,
                difficulty    = j_d_new,
                last_reviewed = j_state.last_reviewed,
                n_reviews     = j_state.n_reviews,
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _cold_start(self, concept_label: str) -> MemoryState:
        """Initialise (S, D) from population priors for an unseen concept."""
        stats = self._get_stats(concept_label)
        d0    = stats.mean_d0
        # Initial stability assumes the student has population-average properties.
        s0    = self._params.s0_correct * max(0.5, 1.0 - d0 * 0.4)
        return MemoryState(stability=s0, difficulty=d0, last_reviewed=None, n_reviews=0)

    def _get_stats(self, concept_label: str) -> ConceptStats:
        if concept_label not in self._stats:
            # Fallback for unseen labels (should not happen in normal use).
            logger.warning("No population stats for '%s'; using global defaults.", concept_label)
            return ConceptStats(
                concept_label  = concept_label,
                mean_accuracy  = 0.65,
                median_rt_ms   = 30_000.0,
                iqr_rt_ms      = 30_000.0,
                n_interactions = 0,
                n_students     = 0,
            )
        return self._stats[concept_label]

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def concept_labels(self) -> list[str]:
        """All 101 concept labels for which population stats are available."""
        return list(self._stats.keys())

    def student_summary(self, student_id: int) -> pd.DataFrame:
        """Return a DataFrame of (S, D, R_now, n_reviews) for every concept
        this student has interacted with, sorted by retrievability."""
        rows = []
        now = datetime.now(tz=timezone.utc)
        for (sid, label), state in self._states.items():
            if sid != student_id:
                continue
            r = _retrievability(state.stability, state.last_reviewed, now)
            rows.append({
                "concept_label":  label,
                "stability_days": round(state.stability, 3),
                "difficulty":     round(state.difficulty, 3),
                "retrievability": round(r, 3),
                "n_reviews":      state.n_reviews,
                "last_reviewed":  state.last_reviewed,
            })
        if not rows:
            return pd.DataFrame()
        return (
            pd.DataFrame(rows)
            .sort_values("retrievability", ascending=True)
            .reset_index(drop=True)
        )


# ─────────────────────────────────────────────────────────────────────────────
# Population statistics builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_concept_stats(df: pd.DataFrame) -> dict[str, ConceptStats]:
    """Aggregate per-concept population statistics from the interactions DataFrame."""
    agg = df.groupby("concept_label").agg(
        mean_accuracy   = ("correct",          "mean"),
        median_rt_ms    = ("response_time_ms",  "median"),
        n_interactions  = ("correct",           "count"),
        n_students      = ("student_id",        "nunique"),
    )
    q75 = df.groupby("concept_label")["response_time_ms"].quantile(0.75)
    q25 = df.groupby("concept_label")["response_time_ms"].quantile(0.25)
    agg["iqr_rt_ms"] = (q75 - q25).clip(lower=1_000.0)

    stats: dict[str, ConceptStats] = {}
    for label, row in agg.iterrows():
        stats[str(label)] = ConceptStats(
            concept_label  = str(label),
            mean_accuracy  = float(row["mean_accuracy"]),
            median_rt_ms   = float(row["median_rt_ms"]),
            iqr_rt_ms      = float(row["iqr_rt_ms"]),
            n_interactions = int(row["n_interactions"]),
            n_students     = int(row["n_students"]),
        )
    return stats
