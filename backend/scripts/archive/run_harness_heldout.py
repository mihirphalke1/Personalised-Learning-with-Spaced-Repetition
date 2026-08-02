#!/usr/bin/env python
"""
v5 harness evaluation on held-out students + transfer-λ validation on real data.

Fixes two protocol problems in the v3/v4 harness:

1. Leakage — HLR/DKT/DKVMN were fitted on the first 80% of students (sorted by
   ID), but the harness evaluated ALL students, so the fitted baselines had
   seen the train students' test-tail interactions during training.  Here the
   harness runs ONLY on the held-out 20% of students.  Population concept
   statistics for SM-2 / KARL / memory-model schedulers are likewise computed
   from the training students only.

2. Assumed transfer physics — the cross-concept transfer strength λ=0.3 was
   hand-set, never estimated from data.  Part B sweeps the *memory model's*
   λ over a grid and reports held-out AUC-ROC / log-loss / Brier for each
   value.  The argmax is the empirically fitted λ; if it lands at (or near) 0,
   the transfer term does not improve real-data prediction — report that.

Outputs
-------
  results/harness_heldout_v5.csv                     Table 1 (held-out protocol)
  results/per_interaction_harness_heldout_v5/*.csv   per-interaction predictions
  results/lambda_sweep_v5.csv                        λ grid → held-out metrics

Usage (from backend/ with venv active):
    python scripts/run_harness_heldout.py
Expected runtime: ~5-10 min on CPU.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.gmt_srs import GMTScheduler
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.dkvmn import DKVMNScheduler, DKVMN as _DKVMN
from src.baselines.dkt import DKTScheduler, DKTModel as _DKTModel
from src.baselines.karl import KARLScheduler
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

OUT_DIR = _BACKEND / "results/per_interaction_harness_heldout_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

cpu = torch.device("cpu")


def _metrics_from_csv(path: Path) -> dict:
    d = pd.read_csv(path)
    R = d["R_pred"].to_numpy(dtype=float)
    y = d["correct"].to_numpy(dtype=int)
    R_c = np.clip(R, 1e-6, 1 - 1e-6)
    return {
        "AUC-ROC":  round(float(roc_auc_score(y, R)), 4),
        "Log-Loss": round(float(log_loss(y, R_c)), 4),
        "Brier":    round(float(np.mean((R - y) ** 2)), 4),
    }


def main() -> None:
    results_dir = _BACKEND / "results"

    # ── Data & split (same student ordering as baseline training) ────────────
    log.info("Loading interactions …")
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    students = np.sort(df["student_id"].unique())
    n_train  = max(1, int(len(students) * 0.8))
    train_students = set(students[:n_train])
    train_df = df[df["student_id"].isin(train_students)].copy()
    test_df  = df[~df["student_id"].isin(train_students)].copy()
    log.info("Split: %d train students, %d held-out students (%d held-out interactions)",
             n_train, len(students) - n_train, len(test_df))

    # Population stats from TRAIN students only (no leakage into eval).
    concept_stats = _build_concept_stats(train_df)

    log.info("Loading GAT checkpoint …")
    ckpt         = torch.load(_BACKEND / "results/gat_encoder.pt",
                              map_location="cpu", weights_only=False)
    embeddings   = ckpt["embeddings"].numpy()
    node_labels  = list(ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}

    # ─────────────────────────────────────────────────────────────────────────
    # Part A — held-out harness, all 6 methods
    # ─────────────────────────────────────────────────────────────────────────
    log.info("Building schedulers …")
    sm2 = SM2Scheduler.from_concept_stats(concept_stats)
    hlr = HLRScheduler.fit(train_df)

    dkvmn_model = _DKVMN(num_c=101, dim_s=50, size_m=20, dropout=0.2,
                         emb_type="qid").to(cpu)
    dkvmn_model.load_state_dict(torch.load(_BACKEND / "results/dkvmn_sim.pt",
                                           map_location=cpu, weights_only=True))
    dkvmn_model.eval()
    dkvmn_sched = DKVMNScheduler(dkvmn_model, label_to_idx, device=cpu)

    dkt_model = _DKTModel(n_concepts=101, hidden_dim=128, dropout=0.2).to(cpu)
    dkt_model.load_state_dict(torch.load(_BACKEND / "results/dkt_sim.pt",
                                         map_location=cpu, weights_only=True))
    dkt_model.eval()
    dkt_sched = DKTScheduler(dkt_model, label_to_idx, device=cpu)

    karl = KARLScheduler.build(train_df)

    gmt_mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.3))
    gmt    = GMTScheduler(gmt_mm, embeddings, label_to_idx, transfer_lambda=0.3)

    methods = [
        ("SM-2",               "Classical",      sm2),
        ("HLR",                "Classical",      hlr),
        ("DKVMN",              "Deep",           dkvmn_sched),
        ("DKT/DRL-SRS",        "Deep",           dkt_sched),
        ("KARL",               "Deep/Retrieval", karl),
        ("Proposed (GMT-SRS)", "Proposed",       gmt),
    ]

    rows: list[dict] = []
    for name, group, sched in methods:
        log.info("Harness (held-out): %s …", name)
        harness  = EvaluationHarness(sched, scheduler_name=name)
        out_path = OUT_DIR / f"{name.replace('/', '_').replace(' ', '_')}.csv"
        result   = harness.evaluate(test_df, warmup_frac=0.8, output_path=out_path)
        extra    = _metrics_from_csv(out_path)
        rows.append({
            "Method": name, "Group": group,
            "AUC-ROC":  round(result.auc_roc, 4),
            "MAE":      round(result.mae, 4),
            "Log-Loss": extra["Log-Loss"],
            "Brier":    extra["Brier"],
            "Forgetting Rate (R<0.5)": round(result.forgetting_rate, 4),
            "Avg R at Review":         round(result.avg_r_at_review, 4),
            "N Students":              result.n_students,
            "N Test Interactions":     result.n_test_interactions,
        })
        log.info("  AUC=%.4f  Brier=%.4f  (%d students, %d test pairs)",
                 result.auc_roc, extra["Brier"],
                 result.n_students, result.n_test_interactions)

    harness_df = (pd.DataFrame(rows)
                  .sort_values("AUC-ROC", ascending=False)
                  .reset_index(drop=True))
    out = results_dir / "harness_heldout_v5.csv"
    harness_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print("\nTable — Held-Out Harness v5")
    print(harness_df.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────────
    # Part B — λ sweep: does the transfer term help predict real outcomes?
    # ─────────────────────────────────────────────────────────────────────────
    log.info("λ sweep over %s …", LAMBDA_GRID)
    sweep_rows: list[dict] = []
    for lam in LAMBDA_GRID:
        mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=lam))
        if lam > 0.0:
            mm.attach_transfer_graph(embeddings, label_to_idx)
        harness  = EvaluationHarness(mm, scheduler_name=f"MemoryModel λ={lam}")
        out_path = OUT_DIR / f"memory_model_lambda_{lam}.csv"
        result   = harness.evaluate(test_df, warmup_frac=0.8, output_path=out_path)
        extra    = _metrics_from_csv(out_path)
        sweep_rows.append({
            "lambda":   lam,
            "AUC-ROC":  round(result.auc_roc, 4),
            "MAE":      round(result.mae, 4),
            "Log-Loss": extra["Log-Loss"],
            "Brier":    extra["Brier"],
            "Forgetting Rate (R<0.5)": round(result.forgetting_rate, 4),
            "Avg R at Review":         round(result.avg_r_at_review, 4),
        })
        log.info("  λ=%.2f → AUC=%.4f  Log-Loss=%.4f  Brier=%.4f",
                 lam, result.auc_roc, extra["Log-Loss"], extra["Brier"])

    sweep_df = pd.DataFrame(sweep_rows)
    out = results_dir / "lambda_sweep_v5.csv"
    sweep_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print("\nTable — Transfer λ Sweep (held-out students, MemoryModel)")
    print(sweep_df.to_string(index=False))

    best = sweep_df.loc[sweep_df["AUC-ROC"].idxmax()]
    lam0 = sweep_df[sweep_df["lambda"] == 0.0].iloc[0]
    print(f"\nFitted λ (argmax held-out AUC): {best['lambda']}  "
          f"(AUC {best['AUC-ROC']:.4f} vs λ=0 AUC {lam0['AUC-ROC']:.4f})")
    if best["lambda"] == 0.0 or best["AUC-ROC"] - lam0["AUC-ROC"] < 0.002:
        print("→ Transfer term does NOT meaningfully improve real-data prediction.")
    else:
        print("→ Transfer term improves real-data prediction.")


if __name__ == "__main__":
    main()
