#!/usr/bin/env python
"""
Sanity check for cross-concept memory transfer in MemoryModel.

Protocol
--------
1. Load GAT embeddings and find the (A, B) pair with the highest cosine
   similarity (excluding A == B).
2. Build two MemoryModels: one with transfer (λ=0.3), one without (λ=0.0).
3. Day 0  — seed both A and B with a single correct interaction in both models
             so B starts with a reviewed state.
4. Days 1–5 — review ONLY concept A (correct) each day.  B receives no direct
              reviews.
5. Print a side-by-side R trajectory for A and B under both models.
6. Expected: B's R in the transfer model decays more slowly (or even rises)
             relative to B's R in the no-transfer model.

Usage (from backend/ with venv active):
    python scripts/sanity_transfer.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import torch

from src.memory.memory_model import MemoryModel, MemoryParams, ConceptStats


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_embeddings() -> tuple[np.ndarray, list[str]]:
    ckpt = torch.load(
        str(_BACKEND / "results/gat_encoder.pt"),
        map_location="cpu",
        weights_only=False,
    )
    emb    = ckpt["embeddings"].numpy()          # (N, D)
    labels = list(ckpt["node_labels"])
    return emb, labels


def _find_top_pair(emb: np.ndarray, labels: list[str]) -> tuple[str, str, float]:
    """Return (label_A, label_B, cosine_similarity) for the most similar pair."""
    norms   = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_n   = emb / (norms + 1e-9)
    sim_mat = emb_n @ emb_n.T                   # (N, N)
    np.fill_diagonal(sim_mat, -1.0)             # exclude self-similarity
    idx     = int(np.argmax(sim_mat))
    i, j    = divmod(idx, sim_mat.shape[1])
    return labels[i], labels[j], float(sim_mat[i, j])


def _minimal_model(transfer_lambda: float) -> MemoryModel:
    """Build a MemoryModel with a single generic concept stat (we don't need
    real population stats for this sanity check)."""
    generic = ConceptStats(
        concept_label  = "__generic__",
        mean_accuracy  = 0.65,
        median_rt_ms   = 30_000.0,
        iqr_rt_ms      = 30_000.0,
        n_interactions = 1000,
        n_students     = 100,
    )
    # We'll override per-concept stats by providing a full dict
    return MemoryModel(
        concept_stats = {},          # will be populated below
        params        = MemoryParams(transfer_lambda=transfer_lambda),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading GAT embeddings …")
    emb, labels = _load_embeddings()
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    label_A, label_B, sim_AB = _find_top_pair(emb, labels)
    print(f"Most similar pair:  A = '{label_A}'  B = '{label_B}'  cos = {sim_AB:.4f}\n")

    # ── Build two models ──────────────────────────────────────────────────────
    generic_stat = ConceptStats(
        concept_label  = "generic",
        mean_accuracy  = 0.65,
        median_rt_ms   = 30_000.0,
        iqr_rt_ms      = 30_000.0,
        n_interactions = 1000,
        n_students     = 100,
    )
    concept_stats = {label_A: generic_stat, label_B: generic_stat}

    model_no = MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.0))
    model_tr = MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.3))

    model_tr.attach_transfer_graph(emb, label_to_idx)
    # model_no intentionally has no transfer graph attached

    STUDENT = 1
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def ts(day: int) -> datetime:
        return t0 + timedelta(days=day)

    # ── Day 0: seed both A and B ──────────────────────────────────────────────
    for model in (model_no, model_tr):
        model.update(STUDENT, label_A, correct=1, rt_ms=30_000.0, timestamp=ts(0))
        model.update(STUDENT, label_B, correct=1, rt_ms=30_000.0, timestamp=ts(0))

    # ── Days 1–5: review only A ───────────────────────────────────────────────
    header = (
        f"{'Day':>4}  "
        f"{'R(A) no-transfer':>18}  "
        f"{'R(A) transfer':>15}  "
        f"{'R(B) no-transfer':>18}  "
        f"{'R(B) transfer':>15}  "
        f"{'ΔR(B)':>8}"
    )
    print(header)
    print("─" * len(header))

    for day in range(1, 8):
        # Review A on days 1-5 only
        if day <= 5:
            for model in (model_no, model_tr):
                model.update(STUDENT, label_A, correct=1, rt_ms=30_000.0, timestamp=ts(day))

        query_time = ts(day) + timedelta(hours=12)   # mid-day snapshot

        rA_no = model_no.retrievability(STUDENT, label_A, query_time)
        rB_no = model_no.retrievability(STUDENT, label_B, query_time)
        rA_tr = model_tr.retrievability(STUDENT, label_A, query_time)
        rB_tr = model_tr.retrievability(STUDENT, label_B, query_time)
        delta  = rB_tr - rB_no

        marker = " ← transfer lift" if delta > 0.005 else ""
        print(
            f"{day:>4}  "
            f"{rA_no:>18.4f}  "
            f"{rA_tr:>15.4f}  "
            f"{rB_no:>18.4f}  "
            f"{rB_tr:>15.4f}  "
            f"{delta:>+8.4f}{marker}"
        )

    print()
    print(f"Transfer λ = 0.3, cos(A, B) = {sim_AB:.4f}")
    print("Expected: ΔR(B) > 0 (transfer model keeps B higher than no-transfer model)")


if __name__ == "__main__":
    main()
