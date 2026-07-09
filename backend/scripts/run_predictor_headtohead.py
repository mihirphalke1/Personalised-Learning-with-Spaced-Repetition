#!/usr/bin/env python
"""
v5 — Step 2 of the predictor component: does a dedicated predictor head
(DKVMN) power a sharper "about to forget" signal than the calibrated
memory-model head?

Both predictors are evaluated on the SAME held-out students, and both are
calibrated identically.  To avoid any leakage — DKVMN was trained on the
train students, and a calibrator must not see its own test data — the 797
held-out students are split 50/50 by sorted student_id:
    calib half → fit the isotonic calibrator
    test  half → report all metrics
This is symmetric and clean for both models (neither trained on held-out).

Predictors (held-out per-interaction predictions already on disk)
-----------------------------------------------------------------
  Memory model (λ=0.05, GAT)  results/per_interaction_calibration_v5/_calib_pairs_eval_heldout.csv
  DKVMN                       results/per_interaction_harness_heldout_v5/DKVMN.csv
  DKT/DRL-SRS  (reference)    results/per_interaction_harness_heldout_v5/DKT_DRL-SRS.csv

Metric focus = the product job: detect failures ("about to forget").
  AUC (discrimination, calibration-invariant)
  Brier / ECE  (calibration quality, post-fit)
  Fail average-precision (threshold-free failure detection)
  Best-F1 warning: precision / recall / the P(recall) threshold to warn at

Outputs
-------
  results/predictor_headtohead_v5.csv
  results/final/tables/predictor_headtohead_v5.csv   (copy for the paper)

Usage (from backend/ with venv active):
    python scripts/run_predictor_headtohead.py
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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

EPS = 1e-6
N_BINS = 10

PREDICTORS = {
    "Memory model (λ=0.05, GAT)":
        _BACKEND / "results/per_interaction_calibration_v5/_calib_pairs_eval_heldout.csv",
    "DKVMN (dedicated head)":
        _BACKEND / "results/per_interaction_harness_heldout_v5/DKVMN.csv",
    "DKT/DRL-SRS (reference)":
        _BACKEND / "results/per_interaction_harness_heldout_v5/DKT_DRL-SRS.csv",
}


def _ece(p, y, n_bins=N_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece, n = 0.0, len(p)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(ece)


def _forgetting_catch(p, y):
    """positive class = failure (correct==0); warn when P(recall) is low."""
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


def main() -> None:
    # Determine the shared held-out student split from the memory-model file
    ref = pd.read_csv(PREDICTORS["Memory model (λ=0.05, GAT)"])
    students = np.sort(ref["student_id"].unique())
    half = len(students) // 2
    calib_students = set(students[:half])
    test_students  = set(students[half:])
    log.info("Held-out split: %d calib students, %d test students",
             len(calib_students), len(test_students))

    rows = []
    for name, path in PREDICTORS.items():
        d = pd.read_csv(path)
        c = d[d["student_id"].isin(calib_students)]
        t = d[d["student_id"].isin(test_students)]
        Rc, yc = c["R_pred"].to_numpy(float), c["correct"].to_numpy(int)
        Rt, yt = t["R_pred"].to_numpy(float), t["correct"].to_numpy(int)

        # AUC is calibration-invariant → report on raw test scores
        auc = float(roc_auc_score(yt, Rt))

        # Fit isotonic on calib half, apply to test half
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(Rc, yc)
        pt = iso.predict(Rt)
        ptc = np.clip(pt, EPS, 1 - EPS)

        ap, best = _forgetting_catch(pt, yt)
        rows.append({
            "predictor": name,
            "n_test": len(yt),
            "AUC": round(auc, 4),
            "Brier(cal)": round(brier_score_loss(yt, pt), 4),
            "LogLoss(cal)": round(log_loss(yt, ptc), 4),
            "ECE(cal)": round(_ece(pt, yt), 4),
            "Fail_AvgPrec": round(ap, 4),
            "BestF1": round(best["f1"], 4),
            "BestF1_Precision": round(best["precision"], 4),
            "BestF1_Recall": round(best["recall"], 4),
            "Warn_below_P(recall)": round(best["warn_below_R"], 4),
        })
        log.info("  %-28s AUC=%.4f  FailAP=%.4f  bestF1=%.4f (P=%.2f R=%.2f)",
                 name, auc, ap, best["f1"], best["precision"], best["recall"])

    base_fail = round(1 - float(ref[ref["student_id"].isin(test_students)]
                                ["correct"].mean()), 4)
    res = pd.DataFrame(rows)
    out = _BACKEND / "results/predictor_headtohead_v5.csv"
    res.to_csv(out, index=False)
    (_BACKEND / "results/final/tables").mkdir(parents=True, exist_ok=True)
    res.to_csv(_BACKEND / "results/final/tables/predictor_headtohead_v5.csv",
               index=False)
    log.info("Saved → %s", out)

    print(f"\nPredictor head-to-head (held-out test half, calibrated). "
          f"Base fail rate = {base_fail}")
    print(res.to_string(index=False))

    mem = res[res["predictor"].str.startswith("Memory")].iloc[0]
    dkv = res[res["predictor"].str.startswith("DKVMN")].iloc[0]
    print("\nVERDICT")
    print(f"  Discrimination (AUC):  memory {mem['AUC']}  vs  DKVMN {dkv['AUC']}")
    print(f"  Failure detection (AP): memory {mem['Fail_AvgPrec']}  vs  "
          f"DKVMN {dkv['Fail_AvgPrec']}  (chance ≈ {base_fail})")
    print(f"  'About to forget' at best F1:")
    print(f"     memory: warn below P(recall) {mem['Warn_below_P(recall)']} → "
          f"precision {mem['BestF1_Precision']}, recall {mem['BestF1_Recall']}")
    print(f"     DKVMN : warn below P(recall) {dkv['Warn_below_P(recall)']} → "
          f"precision {dkv['BestF1_Precision']}, recall {dkv['BestF1_Recall']}")
    gain = dkv["Fail_AvgPrec"] - mem["Fail_AvgPrec"]
    if gain >= 0.03:
        print(f"  → DKVMN head gives a MEANINGFULLY sharper forgetting signal "
              f"(+{gain:.3f} AP). Worth adding as a dedicated predictor.")
    elif gain > 0.0:
        print(f"  → DKVMN head is marginally sharper (+{gain:.3f} AP); the "
              f"ASSISTments ceiling limits the gain (see Duolingo).")
    else:
        print(f"  → No improvement from the dedicated head on this dataset.")


if __name__ == "__main__":
    main()
