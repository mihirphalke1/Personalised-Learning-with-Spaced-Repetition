"""
BKT-with-forgetting simulated learner — an *independent* generative family for
the scheduling circularity control (PAPER_PLAN.md E6 / Phase 2b).

The default SimulatedLearner shares its physics with GMT-SRS (a continuous
stability/difficulty memory model with exponential forgetting), so a scheduling
win against it can be dismissed as "grading its own homework".  This learner is a
*different paradigm*: Bayesian Knowledge Tracing (Corbett & Anderson 1994) with a
forgetting extension —

    latent p_know ∈ [0,1]          probability the concept is currently known
    forgetting:  p_know(t) = p_know_last · (1 − forget_rate) ** elapsed_days
    emission:    P(correct) = p_know·(1 − slip) + (1 − p_know)·guess
    observe:     Bayesian posterior on p_know given the (correct/incorrect) obs
    learning:    p_know ← p_know_post + (1 − p_know_post)·learn_rate

This is discrete-knowledge + slip/guess + geometric decay — nothing like the
scheduler's belief (continuous S/D + exponential-of-stability + multiplicative
updates).  The scheduler still selects using its own memory-model belief; the
world responds via BKT.  If GMT-SRS still wins here, the win is not an artifact of
belief=world.

Cross-concept transfer (so GMT-SRS's transfer term has something to exploit): on
each review a fraction of the learning gain propagates to graph-related seen
concepts, weighted by embedding cosine similarity — the BKT analogue of the
memory model's stability transfer.

Interface matches SimulatedLearner (respond / retrievability / reset /
attach_transfer_graph / .rng) so it drops into the shared `run_sim` protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np

from src.memory.memory_model import _parse_timestamp
from src.reinforcement_learning.simulated_learner import LearnerResponse


@dataclass
class BKTParams:
    init_know:       float = 0.25   # prior P(known) for a fresh concept
    learn_rate:      float = 0.18   # transition: chance of learning per review
    forget_rate:    float = 0.08    # per-day geometric decay of p_know
    slip:            float = 0.10   # P(wrong | known)
    guess:           float = 0.25   # P(correct | not known)
    transfer_lambda: float = 0.05   # cross-concept learning-gain propagation


@dataclass(slots=True)
class BKTState:
    p_know:        float
    last_reviewed: Optional[datetime]
    n_reviews:     int = 0


class BKTLearner:
    def __init__(self, labels, params: BKTParams | None = None,
                 concept_median_rt_ms: dict | None = None,
                 rng: Optional[np.random.Generator] = None):
        self.params = params or BKTParams()
        self.labels = list(labels)
        self.concept_median_rt_ms = concept_median_rt_ms or {}
        self.student_id = 0
        self.rng = rng or np.random.default_rng()
        self._states: dict[tuple[int, str], BKTState] = {}
        self._emb_norm = None
        self._label_to_idx = None

    # ── transfer graph ──────────────────────────────────────────────────────
    def attach_transfer_graph(self, embeddings, label_to_idx, direction_weights=None):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._emb_norm = (embeddings / (norms + 1e-9)).astype(np.float32)
        self._label_to_idx = dict(label_to_idx)

    # ── session ─────────────────────────────────────────────────────────────
    def reset(self, student_id: Optional[int] = None):
        if student_id is not None:
            self.student_id = student_id
        self._states = {k: v for k, v in self._states.items() if k[0] != self.student_id}

    def _get(self, label) -> BKTState:
        key = (self.student_id, label)
        if key not in self._states:
            self._states[key] = BKTState(self.params.init_know, None, 0)
        return self._states[key]

    def _p_know_now(self, state: BKTState, ts: datetime) -> float:
        if state.last_reviewed is None:
            return state.p_know
        elapsed = max((ts - state.last_reviewed).total_seconds() / 86_400.0, 0.0)
        return state.p_know * (1.0 - self.params.forget_rate) ** elapsed

    def _p_correct(self, p_know: float) -> float:
        return p_know * (1.0 - self.params.slip) + (1.0 - p_know) * self.params.guess

    # ── core interface ──────────────────────────────────────────────────────
    def retrievability(self, concept_label: str, at_time) -> float:
        ts = _parse_timestamp(at_time)
        return self._p_correct(self._p_know_now(self._get(concept_label), ts))

    def respond(self, concept_label: str, timestamp) -> LearnerResponse:
        ts = _parse_timestamp(timestamp)
        state = self._get(concept_label)
        pk_now = self._p_know_now(state, ts)
        p_correct = self._p_correct(pk_now)
        correct = int(self.rng.random() < p_correct)

        # Bayesian posterior on knowledge given the observation
        s, g = self.params.slip, self.params.guess
        if correct:
            num = pk_now * (1.0 - s)
            pk_post = num / (num + (1.0 - pk_now) * g + 1e-12)
        else:
            num = pk_now * s
            pk_post = num / (num + (1.0 - pk_now) * (1.0 - g) + 1e-12)
        pk_new = pk_post + (1.0 - pk_post) * self.params.learn_rate
        gain = pk_new - pk_now

        state.p_know = float(np.clip(pk_new, 0.0, 1.0))
        state.last_reviewed = ts
        state.n_reviews += 1

        self._propagate(concept_label, gain, ts)
        rt_ms = self._sample_rt(concept_label, pk_now, correct)
        return LearnerResponse(concept_label, correct, rt_ms, p_correct,
                               pk_now, state.p_know, 1.0 - state.p_know, ts)

    def _propagate(self, concept_label, gain, ts):
        if self._emb_norm is None or concept_label not in self._label_to_idx or gain <= 0:
            return
        lam = self.params.transfer_lambda
        i = self._label_to_idx[concept_label]
        sims = self._emb_norm @ self._emb_norm[i]
        for j_label, j_idx in self._label_to_idx.items():
            if j_label == concept_label:
                continue
            key = (self.student_id, j_label)
            st = self._states.get(key)
            if st is None or st.last_reviewed is None:
                continue
            w = max(0.0, float(sims[j_idx]))
            if w < 1e-4:
                continue
            st.p_know = float(np.clip(st.p_know + lam * w * gain, 0.0, 1.0))

    def _sample_rt(self, concept_label, p_know, correct):
        median = self.concept_median_rt_ms.get(concept_label, 21_277.0)
        mu = 0.33 - 0.45 * p_know + 0.10 * correct
        return float(np.clip(median * math.exp(mu + self.rng.normal(0, 1.03)), 500.0, 300_000.0))
