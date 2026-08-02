"""
ACT-R declarative-memory simulated learner — a *third* independent generative
family for the scheduling circularity control (PAPER_PLAN.md E6 / Phase 2c).

Family 1 (SimulatedLearner): continuous stability/difficulty, single trace,
    exponential-of-stability forgetting — shares physics with the memory-model
    schedulers (KARL, GMT-SRS, and roughly SM-2/HLR/Leitner).
Family 2 (BKTLearner): discrete latent knowledge, slip/guess emission, geometric
    per-day decay.
Family 3 (this): ACT-R base-level activation (Anderson & Schooler 1991) — a
    *multi-trace, power-law* memory. Every presentation lays down a trace; the
    activation of a chunk is

        B(t) = ln( Σ_j  w_j · (t − t_j)^(−d) )              d ≈ 0.5   (decay)

    and recall is a logistic (Boltzmann) read-out of activation vs. a threshold

        P(recall) = σ( (B + ability − difficulty − τ) / s )

    This is *nothing like* either the schedulers' belief or the other two worlds:
    it is the only family whose forgetting is a power-law and whose memory is the
    SUM over all past rehearsals, so it reproduces the spacing effect endogenously
    (spaced traces keep activation above threshold longer than massed ones). No
    scheduler in the panel — including FSRS (power-law of a *single* stability,
    not a trace sum) — shares this generative process, so a win here cannot be
    "grading its own homework".

Cross-concept transfer (so GMT-SRS's transfer term has something to exploit):
each review lays a fractional trace on graph-related seen concepts, weighted by
embedding cosine — the ACT-R analogue of stability/knowledge transfer.

Interface matches SimulatedLearner / BKTLearner (respond / retrievability / reset
/ attach_transfer_graph / .rng) so it drops into the shared `run_sim` protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from src.memory.memory_model import _parse_timestamp
from src.reinforcement_learning.simulated_learner import LearnerResponse


@dataclass
class ACTRParams:
    decay:           float = 0.5    # base-level power-law decay exponent (d)
    threshold:       float = -0.4   # retrieval threshold τ (activation units)
    noise_s:         float = 0.28   # logistic noise scale (Boltzmann temperature)
    ability_sd:      float = 0.5    # per-student activation offset SD (who)
    difficulty_sd:   float = 0.35   # per-concept activation penalty SD (what)
    transfer_lambda: float = 0.05   # fractional trace laid on graph neighbours


@dataclass(slots=True)
class _Chunk:
    # traces as (timestamp, weight); activation sums power-law over all of them
    traces:        list = field(default_factory=list)
    last_reviewed: Optional[datetime] = None
    n_reviews:     int = 0


_MIN_ELAPSED_DAYS = 1.0 / 1440.0   # 1 minute floor so a fresh trace isn't infinite


class ACTRLearner:
    def __init__(self, labels, params: ACTRParams | None = None,
                 concept_median_rt_ms: dict | None = None,
                 rng: Optional[np.random.Generator] = None):
        self.params = params or ACTRParams()
        self.labels = list(labels)
        self.concept_median_rt_ms = concept_median_rt_ms or {}
        self.student_id = 0
        self.rng = rng or np.random.default_rng()
        self._chunks: dict[tuple[int, str], _Chunk] = {}
        # per-concept intrinsic difficulty — stable across students (fixed rng)
        drng = np.random.default_rng(12345)
        self._difficulty = {
            l: float(drng.normal(0.0, self.params.difficulty_sd)) for l in self.labels
        }
        self._ability = 0.0            # resampled per student in reset()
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
        self._chunks = {k: v for k, v in self._chunks.items() if k[0] != self.student_id}
        self._ability = float(self.rng.normal(0.0, self.params.ability_sd))

    def _get(self, label) -> _Chunk:
        key = (self.student_id, label)
        if key not in self._chunks:
            self._chunks[key] = _Chunk()
        return self._chunks[key]

    # ── ACT-R core ────────────────────────────────────────────────────────────
    def _activation(self, chunk: _Chunk, ts: datetime) -> Optional[float]:
        if not chunk.traces:
            return None
        d = self.params.decay
        acc = 0.0
        for t_j, w_j in chunk.traces:
            elapsed = max((ts - t_j).total_seconds() / 86_400.0, _MIN_ELAPSED_DAYS)
            acc += w_j * elapsed ** (-d)
        if acc <= 0.0:
            return None
        return math.log(acc)

    def _p_recall(self, label: str, chunk: _Chunk, ts: datetime) -> float:
        B = self._activation(chunk, ts)
        if B is None:
            return 0.0
        z = (B + self._ability - self._difficulty.get(label, 0.0) - self.params.threshold) \
            / self.params.noise_s
        return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))

    # ── core interface ──────────────────────────────────────────────────────
    def retrievability(self, concept_label: str, at_time) -> float:
        ts = _parse_timestamp(at_time)
        return self._p_recall(concept_label, self._get(concept_label), ts)

    def respond(self, concept_label: str, timestamp) -> LearnerResponse:
        ts = _parse_timestamp(timestamp)
        chunk = self._get(concept_label)
        p_before = self._p_recall(concept_label, chunk, ts)
        correct = int(self.rng.random() < p_before)

        # every presentation lays a trace; a correct retrieval encodes slightly
        # stronger (ACT-R optimised-learning intuition)
        chunk.traces.append((ts, 1.0 if correct else 0.7))
        chunk.last_reviewed = ts
        chunk.n_reviews += 1

        self._propagate(concept_label, ts, correct)
        p_after = self._p_recall(concept_label, chunk, ts)
        rt_ms = self._sample_rt(concept_label, p_before, correct)
        return LearnerResponse(concept_label, correct, rt_ms, p_before,
                               p_before, p_after, 1.0 - p_after, ts)

    def _propagate(self, concept_label, ts, correct):
        if self._emb_norm is None or concept_label not in self._label_to_idx:
            return
        lam = self.params.transfer_lambda
        if lam <= 0:
            return
        i = self._label_to_idx[concept_label]
        sims = self._emb_norm @ self._emb_norm[i]
        for j_label, j_idx in self._label_to_idx.items():
            if j_label == concept_label:
                continue
            key = (self.student_id, j_label)
            st = self._chunks.get(key)
            if st is None or not st.traces:
                continue
            w = max(0.0, float(sims[j_idx]))
            if w < 1e-4:
                continue
            st.traces.append((ts, lam * w))

    def _sample_rt(self, concept_label, p_recall, correct):
        median = self.concept_median_rt_ms.get(concept_label, 21_277.0)
        mu = 0.33 - 0.45 * p_recall + 0.10 * correct
        return float(np.clip(median * math.exp(mu + self.rng.normal(0, 1.03)), 500.0, 300_000.0))
