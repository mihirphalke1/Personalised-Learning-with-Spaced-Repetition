"""
KARL (Knowledge-Aware Retrieval and Representations aid retention-Based
scheduling — approximation) baseline scheduler.

Inspired by retrieval-augmented SRS scheduling literature, this baseline
augments the forgetting-curve R estimate with a semantic retrieval signal:
when recently studied concepts are semantically similar to the candidate,
the student's retention for the candidate gets a small boost (positive
transfer / proactive facilitation).

Method
------
1. Encode all 101 concept labels with `all-MiniLM-L6-v2`
   (sentence-transformers, 384-dim, L2-normalised).

2. Track per-student interaction history: [(concept_label, timestamp), …].

3. At retrieval time for (student_id, concept_label, at_time):

       R_base   = MemoryModel.retrievability(…)   # forgetting curve

       Retrieve the `n_retrieve` most-recent distinct concepts reviewed
       before at_time (excluding the candidate itself).

       sim_j    = cosine_similarity(emb[candidate], emb[concept_j])
       R_j      = MemoryModel.retrievability(student_id, concept_j, at_time)
       boost    = alpha * mean(sim_j * R_j  for j in retrieved)

       R_karl   = clip(R_base + boost, 0, 1)

   The `R_j` weighting ensures only recently well-retained concepts
   contribute a meaningful boost — forgetting a related concept does not
   help.

Harness interface
-----------------
    .update(student_id, concept_label, correct, rt_ms, timestamp)
    .retrievability(student_id, concept_label, at_time) → float

Parameters
----------
    alpha      : float (default 0.15)
        Weight of the semantic boost.  Tuned to add at most ~0.15 to R_base
        when one maximally similar, perfectly retained concept was just reviewed.
    n_retrieve : int (default 5)
        Number of recent concepts to retrieve for the boost.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from src.memory.memory_model import MemoryModel, _parse_timestamp

logger = logging.getLogger(__name__)


class KARLScheduler:
    """KARL-inspired retrieval-augmented scheduler."""

    def __init__(
        self,
        memory_model:  MemoryModel,
        concept_labels: list[str],
        alpha:         float = 0.15,
        n_retrieve:    int   = 5,
        st_model_name: str   = "all-MiniLM-L6-v2",
    ) -> None:
        self.memory       = memory_model
        self.alpha        = alpha
        self.n_retrieve   = n_retrieve

        logger.info("Encoding %d concept labels with %s …", len(concept_labels), st_model_name)
        st = SentenceTransformer(st_model_name)
        raw = st.encode(concept_labels, batch_size=64, show_progress_bar=False,
                        normalize_embeddings=True)   # (N, 384), L2-normed
        self._emb: dict[str, np.ndarray] = {
            lbl: raw[i] for i, lbl in enumerate(concept_labels)
        }
        # Per-student interaction history: {sid: [(label, ts), ...]}
        self._history: dict[int, list] = {}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def build(
        cls,
        df,
        alpha:      float = 0.15,
        n_retrieve: int   = 5,
    ) -> "KARLScheduler":
        """Build a KARL scheduler from the interaction DataFrame."""
        memory = MemoryModel.from_interactions(df, fit_history=False)
        labels = sorted(memory._stats.keys())
        return cls(memory, labels, alpha=alpha, n_retrieve=n_retrieve)

    # ── Harness protocol ─────────────────────────────────────────────────────

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp,
    ) -> None:
        self.memory.update(student_id, concept_label, correct, rt_ms, timestamp)
        ts = _parse_timestamp(timestamp)
        if student_id not in self._history:
            self._history[student_id] = []
        self._history[student_id].append((concept_label, ts))

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time,
    ) -> float:
        at_ts    = _parse_timestamp(at_time)
        base_R   = self.memory.retrievability(student_id, concept_label, at_ts)

        recent   = self._recent_concepts(student_id, concept_label, at_ts)
        if not recent:
            return base_R

        q_emb = self._emb.get(concept_label)
        if q_emb is None:
            return base_R

        boost_terms = []
        for lbl in recent:
            c_emb = self._emb.get(lbl)
            if c_emb is None:
                continue
            sim = float(np.dot(q_emb, c_emb))           # cosine (already L2-normed)
            R_c = self.memory.retrievability(student_id, lbl, at_ts)
            boost_terms.append(sim * R_c)

        if not boost_terms:
            return base_R

        boost  = self.alpha * float(np.mean(boost_terms))
        return float(np.clip(base_R + boost, 0.0, 1.0))

    # ── Helper ────────────────────────────────────────────────────────────────

    def _recent_concepts(
        self,
        student_id:    int,
        candidate:     str,
        at_time:       datetime,
    ) -> list[str]:
        """Return the n_retrieve most recent distinct concepts reviewed before at_time."""
        hist = self._history.get(student_id, [])
        seen_before = [
            lbl for lbl, ts in reversed(hist)
            if ts < at_time and lbl != candidate
        ]
        # Deduplicate while preserving recency order
        deduped: list[str] = []
        seen_set: set[str] = set()
        for lbl in seen_before:
            if lbl not in seen_set:
                deduped.append(lbl)
                seen_set.add(lbl)
            if len(deduped) >= self.n_retrieve:
                break
        return deduped
