#!/usr/bin/env python
"""
Phase 1 gate (v6 program) — widen the method panel and re-test the central
prediction↔scheduling anti-correlation for statistical significance.

The v5 headline is Spearman ρ = −0.771 between recall-prediction accuracy
(held-out harness AUC-ROC) and scheduling quality (simulation retention), but at
p = 0.07 over only 6 methods — trending, not significant.  This script widens the
panel to 10 pre-registered recall-estimating methods by adding FSRS, SAKT, AKT,
and Leitner, then recomputes ρ with an exact/Monte-Carlo permutation p-value.

GATE: does the anti-correlation reach p < 0.05?  If yes, the thesis is supported
and the v6 program proceeds.  If no, re-scope before Phases 2–4 (PAPER_PLAN.md).

Panel (pre-registered, no cherry-picking): SM-2, HLR, KARL, DKT/DRL-SRS, DKVMN,
GMT-SRS, FSRS, SAKT, AKT, Leitner.  A random scheduler is deliberately excluded:
it is not a recall-estimating method, and as a low-prediction/low-scheduling
point it would distort ρ.

Both evaluations use the exact v5 protocols:
  * Prediction — held-out harness (797 held-out students; train-only pop. stats).
  * Scheduling — SimulatedLearner at the fitted λ=0.05 (100 episodes × 40 steps).
Fresh scheduler instances are built for each evaluation (no state bleed).

Outputs
-------
  results/phase1_gate_panel_v6.csv        per-method AUC + retention + ranks
  results/phase1_gate_correlation_v6.csv  ρ, analytic p, permutation p, verdict
  results/sakt_sim.pt, results/akt_sim.pt trained attention-model checkpoints

Usage (from backend/ with venv active):
    python scripts/run_phase1_gate.py [--epochs 20] [--retrain]
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.karl import KARLScheduler
from src.baselines.fsrs import FSRSScheduler
from src.baselines.leitner import LeitnerScheduler
from src.baselines.dkt import DKTScheduler, DKTModel as _DKTModel
from src.baselines.dkvmn import DKVMNScheduler, DKVMN as _DKVMN
from src.baselines.sakt import train_sakt, SAKTScheduler
from src.baselines.akt import train_akt, AKTScheduler
from src.baselines.gmt_srs import GMTScheduler
from src.evaluation.harness import EvaluationHarness
from scripts._sim_common import (
    SPACING_K, SPACING_PENALTY, load_artifacts, make_learner, run_sim,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

cpu = torch.device("cpu")
LEARNER_LAMBDA = 0.05      # fitted true physics (argmax held-out AUC), v5 §13.3
GMT_LAMBDA     = 0.05      # calibrated operating point for the proposed scheduler
N_PERM         = 200_000   # Monte-Carlo permutations for the correlation p-value


# ─────────────────────────────────────────────────────────────────────────────
# Trained-model handles (shared across fresh wrapper instances)
# ─────────────────────────────────────────────────────────────────────────────

def _load_or_train_attention(train_df, label_to_idx, n_concepts, epochs, retrain):
    res = _BACKEND / "results"
    sakt_ckpt, akt_ckpt = res / "sakt_sim.pt", res / "akt_sim.pt"

    from pykt.models.sakt import SAKT
    from pykt.models.akt import AKT

    if sakt_ckpt.exists() and not retrain:
        log.info("Loading SAKT checkpoint …")
        sakt = SAKT(num_c=n_concepts, seq_len=200, emb_size=64, num_attn_heads=8,
                    dropout=0.2, emb_type="qid")
        sakt.load_state_dict(torch.load(sakt_ckpt, map_location=cpu, weights_only=True))
        sakt.eval()
    else:
        sakt = train_sakt(train_df, label_to_idx, n_concepts=n_concepts,
                          n_epochs=epochs, device=cpu)
        torch.save(sakt.state_dict(), sakt_ckpt)
        log.info("Saved → %s", sakt_ckpt)

    if akt_ckpt.exists() and not retrain:
        log.info("Loading AKT checkpoint …")
        akt = AKT(n_question=n_concepts, n_pid=0, d_model=64, n_blocks=2,
                  dropout=0.2, num_attn_heads=8, kq_same=1, emb_type="qid")
        akt.load_state_dict(torch.load(akt_ckpt, map_location=cpu, weights_only=True))
        akt.eval()
    else:
        akt = train_akt(train_df, label_to_idx, n_concepts=n_concepts,
                        n_epochs=epochs, device=cpu)
        torch.save(akt.state_dict(), akt_ckpt)
        log.info("Saved → %s", akt_ckpt)

    return sakt, akt


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()

    results_dir = _BACKEND / "results"

    # ── Data & split (identical to run_harness_heldout.py) ───────────────────
    log.info("Loading interactions …")
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    students = np.sort(df["student_id"].unique())
    n_train  = max(1, int(len(students) * 0.8))
    train_students = set(students[:n_train])
    train_df = df[df["student_id"].isin(train_students)].copy()
    test_df  = df[~df["student_id"].isin(train_students)].copy()
    concept_stats_train = _build_concept_stats(train_df)
    all_labels = sorted(df["concept_label"].unique())
    label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}
    n_concepts = len(all_labels)
    log.info("Split: %d train / %d held-out students", n_train, len(students) - n_train)

    ckpt = torch.load(results_dir / "gat_encoder.pt", map_location="cpu", weights_only=False)
    embeddings = ckpt["embeddings"].numpy()

    # ── Trained deep models (shared handles) ─────────────────────────────────
    dkvmn_model = _DKVMN(num_c=n_concepts, dim_s=50, size_m=20, dropout=0.2, emb_type="qid")
    dkvmn_model.load_state_dict(torch.load(results_dir / "dkvmn_sim.pt",
                                           map_location=cpu, weights_only=True))
    dkvmn_model.eval()
    dkt_model = _DKTModel(n_concepts=n_concepts, hidden_dim=128, dropout=0.2)
    dkt_model.load_state_dict(torch.load(results_dir / "dkt_sim.pt",
                                         map_location=cpu, weights_only=True))
    dkt_model.eval()
    sakt_model, akt_model = _load_or_train_attention(
        train_df, label_to_idx, n_concepts, args.epochs, args.retrain)

    # ── Fresh-instance factories (one per evaluation; no state bleed) ─────────
    # `cs` chooses the concept-stats source: train-only for the held-out harness,
    # full for the simulation (matches run_harness_heldout / run_table2_fitted).
    def factory(name, cs):
        if name == "SM-2":     return SM2Scheduler.from_concept_stats(cs)
        if name == "FSRS":     return FSRSScheduler.from_concept_stats(cs)
        if name == "Leitner":  return LeitnerScheduler()
        if name == "HLR":      return HLRScheduler.fit(train_df)
        if name == "KARL":     return KARLScheduler.build(train_df)
        if name == "DKVMN":    return DKVMNScheduler(dkvmn_model, label_to_idx, device=cpu)
        if name == "DKT/DRL-SRS": return DKTScheduler(dkt_model, label_to_idx, device=cpu)
        if name == "SAKT":     return SAKTScheduler(sakt_model, label_to_idx, device=cpu)
        if name == "AKT":      return AKTScheduler(akt_model, label_to_idx, device=cpu)
        if name == "GMT-SRS":
            mm = MemoryModel(cs, MemoryParams(transfer_lambda=GMT_LAMBDA))
            return GMTScheduler(mm, embeddings, label_to_idx,
                                transfer_lambda=GMT_LAMBDA,
                                spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY)
        raise KeyError(name)

    panel = [
        ("SM-2", "Classical"), ("HLR", "Classical"), ("KARL", "Deep/Retrieval"),
        ("DKT/DRL-SRS", "Deep"), ("DKVMN", "Deep"), ("GMT-SRS", "Proposed"),
        ("FSRS", "SRS"), ("SAKT", "Deep"), ("AKT", "Deep"), ("Leitner", "SRS"),
    ]

    # ── Task 1 — prediction (held-out harness AUC) ───────────────────────────
    log.info("── Prediction task (held-out harness) ──")
    auc = {}
    for name, _ in panel:
        sched = factory(name, concept_stats_train)
        res = EvaluationHarness(sched, scheduler_name=name).evaluate(test_df, warmup_frac=0.8)
        auc[name] = res.auc_roc
        log.info("  %-14s AUC=%.4f", name, res.auc_roc)

    # ── Task 2 — scheduling (simulation retention at fitted λ) ───────────────
    log.info("── Scheduling task (simulation, λ=%.2f) ──", LEARNER_LAMBDA)
    _, concept_stats_full, sim_labels, sim_emb, sim_l2i, load_est = load_artifacts()
    retention = {}
    for seed, (name, _) in enumerate(panel, start=1):
        learner = make_learner(df, learner_lambda=LEARNER_LAMBDA,
                               embeddings=sim_emb, label_to_idx=sim_l2i)
        sched = factory(name, concept_stats_full)
        r, _ = run_sim(sched, learner, load_est, sim_labels, sched_seed=seed)
        retention[name] = r["avg_final_retention"]
        log.info("  %-14s retention=%.4f", name, r["avg_final_retention"])

    # ── Assemble panel table ─────────────────────────────────────────────────
    rows = [{"Method": n, "Group": g,
             "Pred_AUC": round(auc[n], 4),
             "Sched_Retention": round(retention[n], 4)} for n, g in panel]
    pdf = pd.DataFrame(rows)
    pdf["Pred_Rank"]  = pdf["Pred_AUC"].rank(ascending=False).astype(int)
    pdf["Sched_Rank"] = pdf["Sched_Retention"].rank(ascending=False).astype(int)
    pdf = pdf.sort_values("Pred_AUC", ascending=False).reset_index(drop=True)
    out1 = results_dir / "phase1_gate_panel_v6.csv"
    pdf.to_csv(out1, index=False)
    print("\nPhase-1 panel (10 methods)")
    print(pdf.to_string(index=False))

    # ── Anti-correlation + permutation p-value ───────────────────────────────
    a = pdf["Pred_AUC"].to_numpy()
    s = pdf["Sched_Retention"].to_numpy()
    rho, p_analytic = spearmanr(a, s)

    # Permutation null: shuffle scheduling values against fixed prediction values.
    ar = pd.Series(a).rank().to_numpy()
    sr = pd.Series(s).rank().to_numpy()
    n = len(ar)
    rng = np.random.default_rng(42)
    exact = math.factorial(n) <= N_PERM
    if exact:
        perms = list(itertools.permutations(range(n)))
        null = np.array([_rho_from_ranks(ar, sr[list(p)]) for p in perms])
    else:
        null = np.array([_rho_from_ranks(ar, sr[rng.permutation(n)])
                         for _ in range(N_PERM)])
    p_perm = float(np.mean(np.abs(null) >= abs(rho) - 1e-12))

    verdict = "PASS (p<0.05)" if p_perm < 0.05 else "FAIL (p>=0.05)"
    corr = pd.DataFrame([{
        "n_methods": n, "spearman_rho": round(float(rho), 4),
        "p_analytic": round(float(p_analytic), 4),
        "p_permutation": round(p_perm, 5),
        "permutation_type": "exact" if exact else f"MC({N_PERM})",
        "gate_verdict": verdict,
    }])
    out2 = results_dir / "phase1_gate_correlation_v6.csv"
    corr.to_csv(out2, index=False)

    print("\n" + "=" * 60)
    print("PHASE 1 GATE — prediction↔scheduling anti-correlation")
    print("=" * 60)
    print(f"  methods           : {n}")
    print(f"  Spearman ρ        : {rho:+.4f}")
    print(f"  analytic p        : {p_analytic:.4f}")
    print(f"  permutation p     : {p_perm:.5f}  ({'exact' if exact else f'MC {N_PERM}'})")
    print(f"  GATE              : {verdict}")
    print("=" * 60)
    log.info("Saved → %s , %s", out1, out2)


def _rho_from_ranks(r1: np.ndarray, r2: np.ndarray) -> float:
    """Spearman ρ from two rank vectors (Pearson on ranks)."""
    r1 = r1 - r1.mean(); r2 = r2 - r2.mean()
    denom = np.sqrt((r1 ** 2).sum() * (r2 ** 2).sum())
    return float((r1 * r2).sum() / denom) if denom > 0 else 0.0


if __name__ == "__main__":
    main()
