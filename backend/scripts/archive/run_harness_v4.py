#!/usr/bin/env python
"""
Fresh harness evaluation for all 6 methods (v4).

v4 originally copied harness_results_v3.csv because spacing only affects
simulation scheduling decisions, not replay-based R-prediction.  This script
runs the harness fresh for all 6 methods to produce per-interaction prediction
files needed for bootstrap confidence intervals.

Results are deterministic (harness replays historical sequences; no RNG).
Aggregate numbers should match harness_results_v3.csv exactly for all methods.

Outputs
-------
  backend/results/per_interaction_harness_v4/{method}.csv
    columns: student_id, R_pred, correct    (one row per test interaction)

  backend/results/harness_results_v4_fresh.csv
    Aggregate harness table (should be identical to existing harness_results_v4.csv)

Usage (from backend/ with venv active):
    python scripts/run_harness_v4.py
Expected runtime: ~2–4 min on CPU (51,787 test interactions × 6 methods).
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

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.gmt_srs import GMTScheduler
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.dkvmn import DKVMNScheduler, DKVMN as _DKVMN
from src.baselines.dkt import DKTScheduler, DKTModel as _DKTModel
from src.baselines.karl import KARLScheduler
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger()

OUT_DIR = _BACKEND / "results/per_interaction_harness_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

cpu = torch.device("cpu")


def main() -> None:
    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("Loading interactions …")
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    concept_stats = _build_concept_stats(df)

    students  = np.sort(df["student_id"].unique())
    n_train   = max(1, int(len(students) * 0.8))
    train_df  = df[df["student_id"].isin(set(students[:n_train]))].copy()

    # ── Load GAT checkpoint ───────────────────────────────────────────────────
    log.info("Loading GAT checkpoint …")
    ckpt        = torch.load(_BACKEND / "results/gat_encoder.pt",
                             map_location="cpu", weights_only=False)
    embeddings  = ckpt["embeddings"].numpy()
    node_labels = list(ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}

    # ── Build schedulers ──────────────────────────────────────────────────────
    log.info("Building SM-2 …")
    sm2 = SM2Scheduler.from_concept_stats(concept_stats)

    log.info("Fitting HLR …")
    hlr = HLRScheduler.fit(train_df)

    log.info("Loading DKVMN …")
    dkvmn_model = _DKVMN(num_c=101, dim_s=50, size_m=20, dropout=0.2,
                         emb_type="qid").to(cpu)
    dkvmn_model.load_state_dict(torch.load(_BACKEND / "results/dkvmn_sim.pt",
                                           map_location=cpu, weights_only=True))
    dkvmn_model.eval()
    dkvmn_sched = DKVMNScheduler(dkvmn_model, label_to_idx, device=cpu)

    log.info("Loading DKT …")
    dkt_model = _DKTModel(n_concepts=101, hidden_dim=128, dropout=0.2).to(cpu)
    dkt_model.load_state_dict(torch.load(_BACKEND / "results/dkt_sim.pt",
                                         map_location=cpu, weights_only=True))
    dkt_model.eval()
    dkt_sched = DKTScheduler(dkt_model, label_to_idx, device=cpu)

    log.info("Building KARL …")
    karl = KARLScheduler.build(df)

    log.info("Building GMT-SRS …")
    mm  = MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.3))
    gmt = GMTScheduler(mm, embeddings, label_to_idx,
                       transfer_lambda=0.3, spacing_k=3, spacing_penalty=0.3)

    methods = [
        ("SM-2",             "SM-2",          sm2),
        ("HLR",              "HLR",           hlr),
        ("DKVMN",            "DKVMN",         dkvmn_sched),
        ("DKT_DRL-SRS",      "DKT/DRL-SRS",   dkt_sched),
        ("KARL",             "KARL",           karl),
        ("Proposed_GMT-SRS", "Proposed (GMT-SRS)", gmt),
    ]

    # ── Run harness for each method ───────────────────────────────────────────
    agg_rows: list[dict] = []

    for file_stem, display_name, sched in methods:
        log.info("Running harness: %s …", display_name)
        out_path = OUT_DIR / f"{file_stem}.csv"
        harness  = EvaluationHarness(sched, scheduler_name=display_name)
        result   = harness.evaluate(df, warmup_frac=0.8, output_path=out_path)

        log.info("  AUC=%.4f  MAE=%.4f  FR=%.4f  AvgR=%.4f",
                 result.auc_roc, result.mae,
                 result.forgetting_rate, result.avg_r_at_review)

        agg_rows.append({
            "Method":                  display_name,
            "AUC-ROC":                 round(result.auc_roc,         4),
            "MAE":                     round(result.mae,              4),
            "Forgetting Rate (R<0.5)": round(result.forgetting_rate, 4),
            "Avg R at Review":         round(result.avg_r_at_review,  4),
            "N Students":              result.n_students,
            "N Test Interactions":     result.n_test_interactions,
        })

    # ── Save aggregate table ──────────────────────────────────────────────────
    agg_df = pd.DataFrame(agg_rows).sort_values("AUC-ROC", ascending=False)
    agg_path = _BACKEND / "results/harness_results_v4_fresh.csv"
    agg_df.to_csv(agg_path, index=False)
    log.info("Saved aggregate → %s", agg_path)

    print("\nHarness results (fresh v4 run):")
    print(agg_df.to_string(index=False))
    print(f"\nPer-interaction files → {OUT_DIR}/")


if __name__ == "__main__":
    main()
