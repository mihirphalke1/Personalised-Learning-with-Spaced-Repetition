"""
GMT-SRS: Graph-Memory Transfer Scheduler.

Classical SRS schedulers pick the concept with the lowest current
retrievability (greedy argmin-R).  This is suboptimal when memory transfers
across the concept graph, because reviewing concept A lifts retention for all
related concepts simultaneously.

GMT-SRS replaces the argmin-R selection rule with a graph-aware utility
function that estimates the *total retention gain across the whole seen pool*
that would result from reviewing each candidate.

Utility for candidate concept i at time t
------------------------------------------

  U(i) = direct_gain(i) + transfer_gain(i)

  direct_gain(i)  = (1 − R_i) · p_correct(i)
                    The expected retention gain for concept i itself.
                    p_correct is approximated from the concept's current
                    difficulty: p_correct = 1 − difficulty_i.

  transfer_gain(i) = λ · Σ_{j ≠ i, j ∈ seen} max(0, cos(emb_i, emb_j))
                         · (1 − R_j) · p_correct(i)
                    The expected transfer gain to all related seen concepts
                    weighted by cosine similarity.  Each neighbour j receives
                    a fraction λ·w_ij of the direct delta, so the total
                    indirect gain scales with Σ w_ij · (1 − R_j).

  Note: δ_s from a correct review is always positive, so transfer always
  increases stability for related concepts on a correct answer.  We weight
  transfer_gain by p_correct(i) so unreliable candidates get discounted.

Public API  (same interface as SM2Scheduler / HLRScheduler)
-----------------------------------------------------------
    sched = GMTScheduler(memory_model, embeddings, label_to_idx, transfer_lambda=0.3)
    sched.update(student_id, concept_label, correct, rt_ms, timestamp)
    R = sched.retrievability(student_id, concept_label, at_time)
    best = sched.select(student_id, seen_labels, at_time)   # unique to GMT
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from src.memory.memory_model import MemoryModel, _parse_timestamp


class GMTScheduler:
    """Graph-Memory Transfer scheduler.

    Parameters
    ----------
    memory_model :
        Shared MemoryModel instance (already fitted or empty).
        attach_transfer_graph() will be called on it automatically.
    embeddings : np.ndarray, shape (N, D)
        GAT node embeddings (one row per concept).
    label_to_idx : dict[str, int]
        Maps concept_label → row index in `embeddings`.
    transfer_lambda : float
        λ from the MemoryModel transfer rule (default 0.3).
    """

    def __init__(
        self,
        memory_model:    MemoryModel,
        embeddings:      np.ndarray,
        label_to_idx:    dict[str, int],
        transfer_lambda: float = 0.3,
        spacing_k:       int   = 3,
        spacing_penalty: float = 0.3,
    ) -> None:
        self.memory          = memory_model
        self.transfer_lambda = transfer_lambda
        self.spacing_k       = spacing_k        # grace period in steps (days)
        self.spacing_penalty = spacing_penalty  # minimum utility multiplier

        # L2-normalised embeddings for fast cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._emb_norm    = (embeddings / (norms + 1e-9)).astype(np.float32)
        self._label_to_idx = dict(label_to_idx)

        # Wire transfer graph into the shared MemoryModel
        self.memory.attach_transfer_graph(embeddings, label_to_idx)

    # ── Core API ──────────────────────────────────────────────────────────────

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp:     str | datetime,
    ) -> None:
        """Record an interaction; MemoryModel handles state + transfer."""
        self.memory.update(student_id, concept_label, correct, rt_ms, timestamp)

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time:       str | datetime,
    ) -> float:
        """Direct delegation to MemoryModel forgetting curve."""
        return self.memory.retrievability(student_id, concept_label, at_time)

    # ── Selection ─────────────────────────────────────────────────────────────

    def select(
        self,
        student_id:   int,
        seen_labels:  list[str],
        at_time:      str | datetime,
    ) -> tuple[str, dict[str, float]]:
        """Pick the concept whose review maximises expected total retention gain.

        Returns
        -------
        best_label : str
            The selected concept.
        utilities : dict[str, float]
            Full utility scores for all candidates (for logging / debugging).
        """
        at_time = _parse_timestamp(at_time)
        lam     = self.transfer_lambda

        # Precompute current R and difficulty for every seen concept
        r_now: dict[str, float] = {}
        d_now: dict[str, float] = {}
        for lbl in seen_labels:
            state       = self.memory.get_state(student_id, lbl)
            r_now[lbl]  = self.memory.retrievability(student_id, lbl, at_time)
            d_now[lbl]  = state.difficulty

        utilities: dict[str, float] = {}

        for cand in seen_labels:
            p_correct = 1.0 - d_now[cand]   # probability of correct answer

            # Direct gain: expected retention improvement for the reviewed concept
            direct = (1.0 - r_now[cand]) * p_correct

            # Transfer gain: sum over all other seen concepts weighted by similarity
            transfer = 0.0
            if cand in self._label_to_idx:
                i      = self._label_to_idx[cand]
                emb_i  = self._emb_norm[i]
                for j_lbl in seen_labels:
                    if j_lbl == cand:
                        continue
                    if j_lbl not in self._label_to_idx:
                        continue
                    j      = self._label_to_idx[j_lbl]
                    w      = max(0.0, float(self._emb_norm[j] @ emb_i))
                    if w < 1e-4:
                        continue
                    transfer += lam * w * (1.0 - r_now[j_lbl]) * p_correct

            # Spacing penalty: concepts reviewed very recently should be
            # deprioritised so the scheduler spreads effort across the pool.
            # Uses a smooth linear ramp from `spacing_penalty` at t=0 to 1.0
            # at t=spacing_k days, preventing hard discontinuities.
            spacing_factor = 1.0
            if self.spacing_k > 0:
                cand_state = self.memory.get_state(student_id, cand)
                if cand_state.last_reviewed is not None:
                    days_since = (at_time - cand_state.last_reviewed).total_seconds() / 86_400.0
                    if 0.0 <= days_since < self.spacing_k:
                        t = days_since / self.spacing_k        # 0 → 1 over K days
                        spacing_factor = self.spacing_penalty + (1.0 - self.spacing_penalty) * t

            utilities[cand] = (direct + transfer) * spacing_factor

        best = max(utilities, key=utilities.__getitem__)
        return best, utilities

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        memory_model:    MemoryModel,
        ckpt_path:       str,
        transfer_lambda: float = 0.3,
        spacing_k:       int   = 3,
        spacing_penalty: float = 0.3,
    ) -> "GMTScheduler":
        """Build from a saved GAT checkpoint (same format as gat_encoder.pt)."""
        import torch
        ckpt         = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        embeddings   = ckpt["embeddings"].numpy()
        node_labels  = list(ckpt["node_labels"])
        label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}
        return cls(memory_model, embeddings, label_to_idx,
                   transfer_lambda, spacing_k, spacing_penalty)
