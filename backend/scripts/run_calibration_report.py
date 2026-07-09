#!/usr/bin/env python
"""
v5 — Step 1 of the "predictor" component: calibrate the memory model's
retrievability R so it can drive a trustworthy "you're about to forget X"
signal.

The raw memory model is a good *scheduler* input but a poorly-calibrated
*probability*: on held-out students it predicts mean R≈0.91 against a true
recall rate of ≈0.66 (systematically over-confident).  This script fits a
calibration map on the TRAIN students and evaluates it on the disjoint
HELD-OUT students, without touching the scheduler.

Predictor under test
--------------------
MemoryModel at the fitted operating point (λ=0.05, GAT transfer) — i.e. the
exact recall estimate GMT-SRS already computes.  Two calibration maps:
  Isotonic  — non-parametric monotonic fit (primary)
  Platt     — logistic on logit(R)          (parametric comparison)

Reported (raw vs isotonic vs platt), all on held-out students
-------------------------------------------------------------
  Brier, Log-Loss, ECE (expected calibration error, 10 bins)
  Average Precision for detecting failures (threshold-free)
  Precision / Recall of the "about to forget" warning at P(recall)<0.5
    and at the F1-optimal threshold
  Reliability curve (mean predicted vs actual per bin)  → CSV + PNG

Outputs
-------
  results/calibration_report_v5.csv
  results/final/tables/calibration_reliability_v5.csv
  results/final/figures/calibration_reliability_v5.png

Usage (from backend/ with venv active):
    python scripts/run_calibration_report.py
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, precision_recall_fscore_support)

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

OPERATING_LAMBDA = 0.05
N_BINS = 10
EPS = 1e-6


def _predict_pairs(concept_stats, embeddings, label_to_idx, eval_df, tag, out_dir):
    """Fresh MemoryModel (λ=0.05, GAT) → held-out (R_pred, correct) via harness."""
    mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=OPERATING_LAMBDA))
    mm.attach_transfer_graph(embeddings, label_to_idx)
    out = out_dir / f"_calib_pairs_{tag}.csv"
    EvaluationHarness(mm, scheduler_name=tag).evaluate(
        eval_df, warmup_frac=0.8, output_path=out)
    d = pd.read_csv(out)
    return d["R_pred"].to_numpy(float), d["correct"].to_numpy(int)


def _ece(p, y, n_bins=N_BINS):
    """Expected calibration error, equal-width bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(ece)


def _reliability(p, y, n_bins=N_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1],
                     "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                     "frac_actual": float(y[m].mean()) if m.any() else np.nan,
                     "count": int(m.sum())})
    return pd.DataFrame(rows)


def _forgetting_catch(p, y):
    """Detect failures (correct==0) by warning when P(recall) is low.
    positive class = failure; score = 1 - P(recall)."""
    fail = 1 - y
    score = 1.0 - p
    ap = float(average_precision_score(fail, score))
    # at fixed warn threshold P(recall) < 0.5  →  score > 0.5
    warn = (score > 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(
        fail, warn, average="binary", zero_division=0)
    # F1-optimal threshold sweep
    best = {"f1": -1.0}
    for thr in np.linspace(0.05, 0.95, 19):
        w = (score > thr).astype(int)
        p_, r_, f_, _ = precision_recall_fscore_support(
            fail, w, average="binary", zero_division=0)
        if f_ > best["f1"]:
            best = {"f1": f_, "precision": p_, "recall": r_,
                    "warn_below_R": float(1.0 - thr)}
    return {"avg_precision": ap,
            "precision@0.5": float(pr), "recall@0.5": float(rc),
            "f1@0.5": float(f1),
            "best_f1": best["f1"], "best_precision": best["precision"],
            "best_recall": best["recall"], "best_warn_below_R": best["warn_below_R"]}


def _metrics_row(name, p, y):
    pc = np.clip(p, EPS, 1 - EPS)
    fc = _forgetting_catch(p, y)
    return {"method": name,
            "brier": round(brier_score_loss(y, p), 4),
            "log_loss": round(log_loss(y, pc), 4),
            "ece": round(_ece(p, y), 4),
            "mean_pred": round(float(p.mean()), 4),
            "base_rate": round(float(y.mean()), 4),
            "fail_avg_precision": round(fc["avg_precision"], 4),
            "warn_precision@R<0.5": round(fc["precision@0.5"], 4),
            "warn_recall@R<0.5": round(fc["recall@0.5"], 4),
            "best_f1": round(fc["best_f1"], 4),
            "best_f1_precision": round(fc["best_precision"], 4),
            "best_f1_recall": round(fc["best_recall"], 4),
            "best_f1_warn_below_R": round(fc["best_warn_below_R"], 4)}


def main() -> None:
    results_dir = _BACKEND / "results"
    tmp_dir = results_dir / "per_interaction_calibration_v5"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading interactions …")
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    students = np.sort(df["student_id"].unique())
    n_train  = max(1, int(len(students) * 0.8))
    train_students = set(students[:n_train])
    train_df = df[df["student_id"].isin(train_students)].copy()
    test_df  = df[~df["student_id"].isin(train_students)].copy()
    concept_stats = _build_concept_stats(train_df)   # train-only (no leakage)

    ckpt         = torch.load(_BACKEND / "results/gat_encoder.pt",
                              map_location="cpu", weights_only=False)
    embeddings   = ckpt["embeddings"].numpy()
    label_to_idx = {lbl: i for i, lbl in enumerate(ckpt["node_labels"])}

    log.info("Generating fit pairs (train students) …")
    R_fit, y_fit = _predict_pairs(concept_stats, embeddings, label_to_idx,
                                  train_df, "fit_train", tmp_dir)
    log.info("Generating eval pairs (held-out students) …")
    R_ev, y_ev = _predict_pairs(concept_stats, embeddings, label_to_idx,
                                test_df, "eval_heldout", tmp_dir)
    log.info("Fit set: %d pairs | Eval set: %d pairs", len(R_fit), len(R_ev))

    # ── Fit calibrators on TRAIN, apply to HELD-OUT ──────────────────────────
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(R_fit, y_fit)
    p_iso = iso.predict(R_ev)

    logit_fit = np.log(np.clip(R_fit, EPS, 1 - EPS) / (1 - np.clip(R_fit, EPS, 1 - EPS)))
    logit_ev  = np.log(np.clip(R_ev, EPS, 1 - EPS) / (1 - np.clip(R_ev, EPS, 1 - EPS)))
    platt = LogisticRegression(max_iter=1000)
    platt.fit(logit_fit.reshape(-1, 1), y_fit)
    p_platt = platt.predict_proba(logit_ev.reshape(-1, 1))[:, 1]

    # ── Metrics ──────────────────────────────────────────────────────────────
    rows = [_metrics_row("raw (uncalibrated)", R_ev, y_ev),
            _metrics_row("isotonic", p_iso, y_ev),
            _metrics_row("platt", p_platt, y_ev)]
    rep = pd.DataFrame(rows)
    out = results_dir / "calibration_report_v5.csv"
    rep.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print("\nCalibration report (held-out students, MemoryModel λ=0.05 + GAT)")
    print(rep.to_string(index=False))

    # ── Reliability curves ───────────────────────────────────────────────────
    rel_raw = _reliability(R_ev, y_ev); rel_raw["method"] = "raw"
    rel_iso = _reliability(p_iso, y_ev); rel_iso["method"] = "isotonic"
    rel_all = pd.concat([rel_raw, rel_iso], ignore_index=True)
    out_dir = results_dir / "final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_all.to_csv(out_dir / "calibration_reliability_v5.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        for rel, name, mk in [(rel_raw, "raw", "o"), (rel_iso, "isotonic", "s")]:
            r = rel.dropna(subset=["mean_pred", "frac_actual"])
            ax.plot(r["mean_pred"], r["frac_actual"], marker=mk, label=name)
        ax.set_xlabel("Mean predicted P(recall)")
        ax.set_ylabel("Actual recall rate")
        ax.set_title("Reliability — held-out students (λ=0.05)")
        ax.legend(loc="upper left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        fig_path = results_dir / "final/figures/calibration_reliability_v5.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(fig_path, dpi=150); plt.close(fig)
        log.info("Saved reliability figure → %s", fig_path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Figure skipped: %s", exc)

    # ── Verdict ──────────────────────────────────────────────────────────────
    raw = rows[0]; iso_r = rows[1]
    print("\nVERDICT")
    print(f"  Over-confidence: raw mean pred {raw['mean_pred']} vs base rate "
          f"{raw['base_rate']}  →  isotonic mean pred {iso_r['mean_pred']}")
    print(f"  ECE: {raw['ece']} (raw) → {iso_r['ece']} (isotonic)")
    print(f"  Brier: {raw['brier']} (raw) → {iso_r['brier']} (isotonic)")
    print(f"  Forgetting-catch (failure detection) avg-precision: "
          f"{iso_r['fail_avg_precision']}  vs base fail rate "
          f"{round(1 - raw['base_rate'], 4)}")
    print(f"  Best-F1 warning: flag when P(recall) < {iso_r['best_f1_warn_below_R']} "
          f"→ precision {iso_r['best_f1_precision']}, recall {iso_r['best_f1_recall']}")


if __name__ == "__main__":
    main()
