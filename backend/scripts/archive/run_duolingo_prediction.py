#!/usr/bin/env python
"""
Duolingo real-timestamp recall-prediction harness (exploratory "once" run).

Tests the central claim that the recall predictor sharpens on real-timestamp
data.  On ASSISTments (synthetic timestamps) the MemoryModel reached AUC≈0.62
and needed calibration; here elapsed time is real, so the forgetting curve has
a genuine signal to exploit.

Protocol: identical held-out harness as the ASSISTments v5 runs — per-user
80/20 warmup/test split; population stats and HLR fit on the train-user split
only; evaluation on the held-out 20% of users.  Predictors:
  MemoryModel (forgetting curve, λ=0)   — our recall predictor core
  HLR (Settles & Meeder)                — this dataset's native model
  SM-2                                  — classical reference

Isotonic calibration fit on train users, applied to held-out users, so the
calibration and forgetting-catch numbers are directly comparable to §7/§8.

Outputs
-------
  results/duolingo_prediction_v5.csv
  results/final/tables/duolingo_prediction_v5.csv

Usage (after preprocess_duolingo.py):
    python scripts/run_duolingo_prediction.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, precision_recall_fscore_support,
                             roc_auc_score)

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

EPS = 1e-6
OUT_DIR = _BACKEND / "results/per_interaction_duolingo_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _ece(p, y, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece, n = 0.0, len(p)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(ece)


def _forgetting_catch(p, y):
    fail = 1 - y
    score = 1.0 - p
    ap = float(average_precision_score(fail, score))
    best = {"f1": -1.0, "precision": 0.0, "recall": 0.0, "warn_below_R": np.nan}
    for thr in np.linspace(0.05, 0.95, 19):
        w = (score > thr).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(
            fail, w, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"f1": f1, "precision": pr, "recall": rc,
                    "warn_below_R": float(1.0 - thr)}
    return ap, best


def _run(name, sched, test_df):
    out = OUT_DIR / f"{name.replace('/', '_')}.csv"
    EvaluationHarness(sched, scheduler_name=name).evaluate(
        test_df, warmup_frac=0.8, output_path=out)
    return pd.read_csv(out)


def main() -> None:
    df = pd.read_csv(_BACKEND / "data/processed/duolingo_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    log.info("Loaded %d interactions, %d users, %d lexemes, recall rate %.3f",
             len(df), df["student_id"].nunique(),
             df["concept_label"].nunique(), df["correct"].mean())

    users = np.sort(df["student_id"].unique())
    n_train = max(1, int(len(users) * 0.8))
    train_users = set(users[:n_train])
    train_df = df[df["student_id"].isin(train_users)].copy()
    test_df  = df[~df["student_id"].isin(train_users)].copy()
    concept_stats = _build_concept_stats(train_df)
    log.info("Split: %d train users, %d held-out users (%d held-out rows)",
             len(train_users), len(users) - n_train, len(test_df))

    # For calibration we need train-user predictions too.
    schedulers = {
        "MemoryModel (forgetting)":
            lambda: MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.0)),
        "HLR": lambda: HLRScheduler.fit(train_df),
        "SM-2": lambda: SM2Scheduler.from_concept_stats(concept_stats),
    }

    base_fail = round(1 - float(test_df["correct"].mean()), 4)
    rows = []
    for name, factory in schedulers.items():
        log.info("=== %s ===", name)
        fit_pred  = _run(f"{name}__fit",  factory(), train_df)
        eval_pred = _run(f"{name}__eval", factory(), test_df)

        Rc, yc = fit_pred["R_pred"].to_numpy(float), fit_pred["correct"].to_numpy(int)
        Rt, yt = eval_pred["R_pred"].to_numpy(float), eval_pred["correct"].to_numpy(int)

        auc = float(roc_auc_score(yt, Rt))
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(Rc, yc)
        pt  = iso.predict(Rt)
        ptc = np.clip(pt, EPS, 1 - EPS)
        ap, best = _forgetting_catch(pt, yt)

        rows.append({
            "predictor": name,
            "n_test": len(yt),
            "AUC": round(auc, 4),
            "Brier(cal)": round(brier_score_loss(yt, pt), 4),
            "LogLoss(cal)": round(log_loss(yt, ptc), 4),
            "ECE(cal)": round(_ece(pt, yt), 4),
            "MeanPred(raw)": round(float(Rt.mean()), 4),
            "Fail_AvgPrec": round(ap, 4),
            "BestF1": round(best["f1"], 4),
            "BestF1_Precision": round(best["precision"], 4),
            "BestF1_Recall": round(best["recall"], 4),
            "Warn_below_P(recall)": round(best["warn_below_R"], 4),
        })
        log.info("  AUC=%.4f  FailAP=%.4f  bestF1=%.4f (P=%.2f R=%.2f)",
                 auc, ap, best["f1"], best["precision"], best["recall"])

    res = pd.DataFrame(rows)
    out = _BACKEND / "results/duolingo_prediction_v5.csv"
    res.to_csv(out, index=False)
    (_BACKEND / "results/final/tables").mkdir(parents=True, exist_ok=True)
    res.to_csv(_BACKEND / "results/final/tables/duolingo_prediction_v5.csv",
               index=False)
    log.info("Saved → %s", out)

    print(f"\nDuolingo real-timestamp recall prediction (base fail rate {base_fail})")
    print(res.to_string(index=False))

    mem = res[res["predictor"].str.startswith("MemoryModel")].iloc[0]
    print("\nVERDICT (compare to ASSISTments: MemoryModel AUC≈0.62, FailAP≈0.34)")
    print(f"  MemoryModel on Duolingo: AUC {mem['AUC']}  FailAP {mem['Fail_AvgPrec']}")
    if mem["AUC"] >= 0.72:
        print("  → Real timestamps SHARPEN the recall predictor substantially, "
              "as predicted. The 'about to forget' signal is much stronger here.")
    elif mem["AUC"] > 0.66:
        print("  → Real timestamps give a moderate improvement over ASSISTments.")
    else:
        print("  → No large improvement; investigate binarisation / subsample.")


if __name__ == "__main__":
    main()
