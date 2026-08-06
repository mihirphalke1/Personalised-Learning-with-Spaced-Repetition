"""
Simulated learner — probabilistic stand-in for a real student.

This is the training environment for the RL scheduler.  Given a concept
selected by the scheduler, the simulated learner produces a response
(correct / incorrect + response time) drawn from distributions fitted to
real student interaction data.

Memory mechanics
----------------
The learner internally runs a MemoryModel that tracks (S, D) per concept.
Retrievability R = exp(−ln2 · t / S) is the primary predictor of both
response accuracy and speed.

Response accuracy model
-----------------------
    P(correct | R) = σ(p_intercept + p_r_weight · R)

    Fitted on ASSISTments replay (251,405 interactions):
        p_intercept = 0.3230   → P(correct | R=0)  ≈ 0.58
        p_r_weight  = 0.4398   → P(correct | R=1)  ≈ 0.68

Response time model
-------------------
    log(rt_ms / concept_median_rt) ~ Normal(μ, σ²)
    μ = rt_intercept + rt_r_weight · R + rt_correct_weight · correct

    Fitted values:
        rt_intercept      =  0.3357
        rt_r_weight       = -0.4654   (higher R → faster)
        rt_correct_weight =  0.1039   (correct answers slightly slower on average
                                       in-session, reflecting harder items attempted)
        rt_log_sigma      =  1.0314
    R² = 0.030  (RT is inherently noisy; the direction of effects is correct)

Persistence format (JSON)
-------------------------
    {
      "params":              { p_intercept, p_r_weight, rt_*, rt_min_ms, rt_max_ms },
      "concept_median_rt_ms": { label: float, ... }
    }

Public API
----------
    learner = SimulatedLearner.fit(df)
    learner.save("results/simulated_learner.json")

    learner = SimulatedLearner.load("results/simulated_learner.json")

    learner.reset()                                          # fresh student
    response = learner.respond("Fractions", timestamp)      # concept → response
    state    = learner.memory_state("Fractions")            # inspect memory
    Rs       = learner.all_retrievabilities(at_time)        # bulk query for RL state
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.memory.memory_model import (
    MemoryModel,
    MemoryParams,
    MemoryState,
    _parse_timestamp,
    _retrievability,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Parameter and response dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SimulatedLearnerParams:
    """Fitted parameters governing the simulated learner's responses."""

    # Accuracy model: P(correct) = σ(p_intercept + p_r_weight * R)
    p_intercept: float = 0.3230
    p_r_weight:  float = 0.4398

    # RT model: log(rt_ms / concept_median) ~ Normal(μ, σ²)
    # μ = rt_intercept + rt_r_weight * R + rt_correct_weight * correct
    rt_intercept:      float = 0.3357
    rt_r_weight:       float = -0.4654
    rt_correct_weight: float = 0.1039
    rt_log_sigma:      float = 1.0314

    # Clamp sampled response times to a plausible range (ms)
    rt_min_ms: float = 500.0
    rt_max_ms: float = 300_000.0


@dataclass(slots=True)
class LearnerResponse:
    """Result of one study interaction."""
    concept_label: str
    correct:       int      # 1 or 0
    rt_ms:         float    # sampled response time in ms
    r_before:      float    # retrievability just before this response
    s_before:      float    # stability (days) before update
    s_after:       float    # stability (days) after update
    d_after:       float    # difficulty after update
    timestamp:     datetime


# ─────────────────────────────────────────────────────────────────────────────
# SimulatedLearner
# ─────────────────────────────────────────────────────────────────────────────

class SimulatedLearner:
    """Probabilistic simulated student for RL training.

    Parameters
    ----------
    params : SimulatedLearnerParams
        Fitted response-generation parameters.
    memory_model : MemoryModel
        Shared population-level model used for (S, D) tracking.
        The learner operates as a single student (student_id) within it.
    concept_median_rt_ms : dict[str, float]
        Per-concept median RT (ms), used to scale sampled response times.
    student_id : int
        Student ID used as the key inside memory_model.
    rng : numpy.random.Generator, optional
        Random number generator for reproducibility.
    """

    def __init__(
        self,
        params:               SimulatedLearnerParams,
        memory_model:         MemoryModel,
        concept_median_rt_ms: dict[str, float],
        student_id:           int = 0,
        rng:                  Optional[np.random.Generator] = None,
    ) -> None:
        self.params               = params
        self.memory_model         = memory_model
        self.concept_median_rt_ms = concept_median_rt_ms
        self.student_id           = student_id
        self.rng                  = rng or np.random.default_rng()

    # ── Factories ─────────────────────────────────────────────────────────────

    @classmethod
    def fit(
        cls,
        df:         pd.DataFrame,
        student_id: int = 0,
        rng_seed:   int = 42,
        memory_params: Optional[MemoryParams] = None,
    ) -> "SimulatedLearner":
        """Fit parameters from the ASSISTments interaction DataFrame.

        Replays the memory model on the training data to compute
        (R, correct, rt_ms) triples, then fits the accuracy and RT models.

        Parameters
        ----------
        df : DataFrame with columns
            student_id, concept_label, correct, response_time_ms, timestamp
        student_id : int
            ID to assign to the simulated student in memory_model.
        rng_seed : int
        """
        logger.info("Building population-level MemoryModel …")
        pop_model = MemoryModel.from_interactions(df, params=memory_params,
                                                   fit_history=False)
        concept_median_rt = {
            lbl: cs.median_rt_ms for lbl, cs in pop_model._stats.items()
        }

        logger.info("Replaying interactions to extract (R, correct, rt_ms) tuples …")
        R_list, C_list, LRT_list = _replay_for_fitting(df, pop_model)

        logger.info("Fitting accuracy model …")
        p_intercept, p_r_weight = _fit_accuracy_model(
            np.array(R_list), np.array(C_list)
        )

        logger.info("Fitting RT model …")
        rt_intercept, rt_r_weight, rt_correct_weight, rt_sigma = _fit_rt_model(
            np.array(R_list), np.array(C_list), np.array(LRT_list)
        )

        params = SimulatedLearnerParams(
            p_intercept       = p_intercept,
            p_r_weight        = p_r_weight,
            rt_intercept      = rt_intercept,
            rt_r_weight       = rt_r_weight,
            rt_correct_weight = rt_correct_weight,
            rt_log_sigma      = rt_sigma,
        )
        logger.info(
            "Fit complete: P(correct|R=0)=%.3f  P(correct|R=1)=%.3f",
            _sigmoid(p_intercept),
            _sigmoid(p_intercept + p_r_weight),
        )

        # Build a fresh MemoryModel for the simulated student
        sim_model = MemoryModel.from_interactions(df, params=memory_params,
                                                   fit_history=False)
        return cls(
            params               = params,
            memory_model         = sim_model,
            concept_median_rt_ms = concept_median_rt,
            student_id           = student_id,
            rng                  = np.random.default_rng(rng_seed),
        )

    @classmethod
    def load(
        cls,
        path:       str | Path,
        df:         Optional[pd.DataFrame] = None,
        student_id: int = 0,
        rng_seed:   int = 42,
        memory_params: Optional[MemoryParams] = None,
    ) -> "SimulatedLearner":
        """Load from a JSON checkpoint produced by .save().

        If df is provided, the MemoryModel is rebuilt with population stats
        from the interaction data.  If df is None, a default MemoryModel
        with the loaded concept stats is used.
        """
        payload = json.loads(Path(path).read_text())
        params  = SimulatedLearnerParams(**payload["params"])
        concept_median_rt = payload["concept_median_rt_ms"]

        if df is not None:
            sim_model = MemoryModel.from_interactions(df, params=memory_params,
                                                       fit_history=False)
        else:
            # Build a minimal MemoryModel from the saved concept stats
            from src.memory.memory_model import ConceptStats
            concept_stats = {
                label: ConceptStats(
                    concept_label  = label,
                    mean_accuracy  = 0.65,
                    median_rt_ms   = med,
                    iqr_rt_ms      = 30_000.0,
                    n_interactions = 0,
                    n_students     = 0,
                )
                for label, med in concept_median_rt.items()
            }
            sim_model = MemoryModel(concept_stats, memory_params)

        return cls(
            params               = params,
            memory_model         = sim_model,
            concept_median_rt_ms = concept_median_rt,
            student_id           = student_id,
            rng                  = np.random.default_rng(rng_seed),
        )

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save fitted params + concept RT baselines to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "params":               asdict(self.params),
            "concept_median_rt_ms": self.concept_median_rt_ms,
        }
        path.write_text(json.dumps(payload, indent=2))
        logger.info("Saved to %s", path)

    # ── Transfer graph ────────────────────────────────────────────────────────

    def attach_transfer_graph(
        self,
        embeddings:        "np.ndarray",
        label_to_idx:      "dict[str, int]",
        direction_weights: "Optional[np.ndarray]" = None,
    ) -> None:
        """Attach GAT embeddings to the learner's internal MemoryModel.

        Once attached, every call to respond() propagates a stability boost
        to graph-related concepts after the reviewed concept is updated —
        mirroring the transfer that GMT-SRS models in its scheduler belief.
        The transfer graph persists across reset() calls (only _states are
        cleared on reset, not the embedding matrix).
        """
        self.memory_model.attach_transfer_graph(embeddings, label_to_idx,
                                                direction_weights=direction_weights)

    # ── Session management ────────────────────────────────────────────────────

    def reset(self, student_id: Optional[int] = None) -> None:
        """Clear all memory states, starting a new simulated student.

        If student_id is given, the new student uses that ID (different slot
        in the memory model).  Otherwise the existing ID is reused with
        cleared states.
        """
        if student_id is not None:
            self.student_id = student_id
        # Drop all states for this student
        keys_to_remove = [
            key for key in self.memory_model._states
            if key[0] == self.student_id
        ]
        for k in keys_to_remove:
            del self.memory_model._states[k]

    # ── Core interface ────────────────────────────────────────────────────────

    def respond(
        self,
        concept_label: str,
        timestamp:     str | datetime,
    ) -> LearnerResponse:
        """Present one concept and return a sampled response.

        This is the primary interface for the RL agent.  It:
          1. Reads the current memory state (R, S, D) for this concept.
          2. Samples correct ~ Bernoulli(P(correct | R)).
          3. Samples rt_ms ~ LogNormal(μ(R, correct), σ²) × concept_median.
          4. Updates the memory model with the sampled response.
          5. Returns a LearnerResponse with all relevant fields.

        Parameters
        ----------
        concept_label : str  — must be one of the 101 graph-node labels
        timestamp     : str | datetime  — when this review is scheduled

        Returns
        -------
        LearnerResponse
        """
        ts    = _parse_timestamp(timestamp)
        state = self.memory_model.get_state(self.student_id, concept_label)

        # Current retrievability just before responding
        r_before  = _retrievability(state.stability, state.last_reviewed, ts)
        s_before  = state.stability

        # Sample correct outcome
        p_correct = _sigmoid(self.params.p_intercept + self.params.p_r_weight * r_before)
        correct   = int(self.rng.random() < p_correct)

        # Sample response time
        rt_ms = self._sample_rt(concept_label, r_before, correct)

        # Update memory model
        new_state = self.memory_model.update(
            student_id    = self.student_id,
            concept_label = concept_label,
            correct       = correct,
            rt_ms         = rt_ms,
            timestamp     = ts,
        )

        return LearnerResponse(
            concept_label = concept_label,
            correct       = correct,
            rt_ms         = rt_ms,
            r_before      = r_before,
            s_before      = s_before,
            s_after       = new_state.stability,
            d_after       = new_state.difficulty,
            timestamp     = ts,
        )

    def memory_state(self, concept_label: str) -> MemoryState:
        """Return the current (S, D) state for a concept."""
        return self.memory_model.get_state(self.student_id, concept_label)

    def all_retrievabilities(self, at_time: str | datetime) -> dict[str, float]:
        """Return {concept_label: R} for every concept this student has seen."""
        return self.memory_model.all_retrievabilities(self.student_id, at_time)

    def retrievability(self, concept_label: str, at_time: str | datetime) -> float:
        """Return R for one concept at a given time."""
        return self.memory_model.retrievability(self.student_id, concept_label, at_time)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _sample_rt(self, concept_label: str, r: float, correct: int) -> float:
        median_rt = self.concept_median_rt_ms.get(concept_label, 21_277.0)
        mu        = (self.params.rt_intercept
                     + self.params.rt_r_weight    * r
                     + self.params.rt_correct_weight * correct)
        log_rt    = mu + self.rng.normal(0.0, self.params.rt_log_sigma)
        rt_ms     = median_rt * math.exp(log_rt)
        return float(np.clip(rt_ms, self.params.rt_min_ms, self.params.rt_max_ms))


# ─────────────────────────────────────────────────────────────────────────────
# Fitting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _replay_for_fitting(
    df:        pd.DataFrame,
    pop_model: MemoryModel,
) -> tuple[list, list, list]:
    """Replay interactions chronologically and record (R, correct, log_rt_res)."""
    df_sorted = df.sort_values(["student_id", "timestamp"]).reset_index(drop=True)

    R_list:   list[float] = []
    C_list:   list[int]   = []
    LRT_list: list[float] = []

    concept_median = {lbl: cs.median_rt_ms for lbl, cs in pop_model._stats.items()}

    for sid, grp in df_sorted.groupby("student_id", sort=False):
        for row in grp.sort_values("timestamp").itertuples(index=False):
            label = str(row.concept_label)
            ts    = _parse_timestamp(str(row.timestamp))
            state = pop_model.get_state(int(row.student_id), label)
            R     = _retrievability(state.stability, state.last_reviewed, ts)

            median_rt = concept_median.get(label, 21_277.0)
            log_rt    = math.log(max(float(row.response_time_ms), 1.0) / median_rt)

            R_list.append(R)
            C_list.append(int(row.correct))
            LRT_list.append(log_rt)

            pop_model.update(int(row.student_id), label, int(row.correct),
                             float(row.response_time_ms), ts)

    return R_list, C_list, LRT_list


def _fit_accuracy_model(R: np.ndarray, C: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=500)
    lr.fit(R.reshape(-1, 1), C.astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def _fit_rt_model(
    R: np.ndarray, C: np.ndarray, LRT: np.ndarray
) -> tuple[float, float, float, float]:
    from sklearn.linear_model import LinearRegression
    X    = np.column_stack([R, C.astype(float)])
    lr   = LinearRegression()
    lr.fit(X, LRT)
    resid = LRT - lr.predict(X)
    return (float(lr.intercept_), float(lr.coef_[0]),
            float(lr.coef_[1]),   float(resid.std()))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))
