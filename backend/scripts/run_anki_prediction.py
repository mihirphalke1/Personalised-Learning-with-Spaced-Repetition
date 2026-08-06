#!/usr/bin/env python
"""
Phase 3 (v6) — Anki forgetting-signal + calibrated alarm (E2b / E10).

On ASSISTments/Duolingo the forgetting signal was weak, so time-aware models
added ~nothing and no sharp "about to forget" alarm was possible.  Anki is the
opposite (scheduler-spaced reviews).  This script quantifies it two ways, both
directly parallel to the Duolingo analysis so the cross-dataset story is rigorous:

  E2b (does forgetting matter?) — one interpretable logistic model over
  leakage-safe streaming features, standardised so coefficients are comparable:
      card_prior (difficulty) · user_ability · log_delta_t (forgetting) ·
      log_i (maturity/stability) · last_rating · is_cold
    Model A (time-blind: difficulty+ability) vs Model B (+ forgetting features).
    ΔAUC(B−A) with bootstrap CI = the forgetting contribution.  On Duolingo this
    was ~0 (forgetting coef −0.18); here it should be large.

  E10 (sharp forgetting alarm?) — calibrate Model B (isotonic, fit on train),
  then report failure(lapse) average-precision, best-F1 precision/recall, ECE —
  comparable to the ASSISTments predictor head-to-head (precision was capped ~0.36
  there).

Output: results/anki_prediction_v6.csv
Usage:  python scripts/run_anki_prediction.py [--data-dir data/raw/anki_full]
"""

from __future__ import annotations

import argparse, glob, logging, sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_recall_fscore_support)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()


def load_anki(data_dir: Path) -> pd.DataFrame:
    frames = []
    for uid, f in enumerate(sorted(glob.glob(str(data_dir / "**/*.tsv"), recursive=True))):
        d = pd.read_csv(f, sep="\t")
        d["user_id"] = uid
        frames.append(d[["user_id", "card_id", "review_time", "i", "delta_t", "review_rating", "y"]])
    return pd.concat(frames, ignore_index=True)


def _ece(p, y, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    e, n = 0.0, len(p)
    for b in range(n_bins):
        m = idx == b
        if m.any(): e += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=_BACKEND / "data/raw/anki_full")
    args = ap.parse_args()

    log.info("Loading Anki …")
    df = load_anki(args.data_dir)
    df = df.sort_values(["user_id", "review_time"]).reset_index(drop=True)
    df["rank"] = df.groupby("user_id").cumcount()
    df["n_u"] = df.groupby("user_id")["review_time"].transform("size")
    df["is_test"] = (df["rank"] >= 0.8 * df["n_u"]).astype(int)
    log.info("  %d reviews, %d users, recall %.3f", len(df), df.user_id.nunique(), df.y.mean())

    # ── leakage-safe streaming features ──────────────────────────────────────
    gu = df.groupby("user_id")
    df["user_ability"] = (gu["y"].cumsum() - df["y"]) / gu.cumcount().replace(0, np.nan)
    global_prior = float(df.loc[df.is_test == 0, "y"].mean())
    df["user_ability"] = df["user_ability"].fillna(global_prior)
    card_prior = df[df.is_test == 0].groupby("card_id")["y"].mean()
    df["card_prior"] = df["card_id"].map(card_prior).fillna(global_prior)
    df["log_delta_t"] = np.log1p(df["delta_t"].clip(lower=0))
    df["log_i"] = np.log1p(df["i"].clip(lower=1))
    df["is_cold"] = (df["i"] <= 1).astype(float)
    gc = df.groupby(["user_id", "card_id"])
    df["last_rating"] = gc["review_rating"].shift(1).fillna(3.0)

    blind = ["card_prior", "user_ability", "is_cold"]
    forget = ["log_delta_t", "log_i", "last_rating"]
    tr, te = df[df.is_test == 0], df[df.is_test == 1]
    y_tr, y_te = tr["y"].to_numpy(), te["y"].to_numpy()

    def fit_eval(feats):
        sc = StandardScaler().fit(tr[feats])
        m = LogisticRegression(max_iter=1000).fit(sc.transform(tr[feats]), y_tr)
        p_tr = m.predict_proba(sc.transform(tr[feats]))[:, 1]
        p_te = m.predict_proba(sc.transform(te[feats]))[:, 1]
        return m, feats, p_tr, p_te, float(roc_auc_score(y_te, p_te))

    mA, fA, _, pA, aucA = fit_eval(blind)
    mB, fB, pB_tr, pB, aucB = fit_eval(blind + forget)

    # ΔAUC bootstrap (E2b)
    rng = np.random.default_rng(0); n = len(y_te); d = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        if len(np.unique(y_te[i])) > 1:
            d.append(roc_auc_score(y_te[i], pB[i]) - roc_auc_score(y_te[i], pA[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])

    # calibrated forgetting alarm (E10) on model B
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pB_tr, y_tr)
    pcal = iso.predict(pB)
    fail = 1 - y_te; score = 1 - pcal
    fail_ap = float(average_precision_score(fail, score))
    best = {"f1": -1}
    for thr in np.linspace(0.05, 0.95, 19):
        pr, rc, f1, _ = precision_recall_fscore_support(fail, (score > thr).astype(int),
                                                        average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"f1": f1, "precision": pr, "recall": rc, "warn_below": 1 - thr}

    print("\n" + "=" * 64)
    print("PHASE 3 — Anki forgetting signal (E2b) + alarm (E10)")
    print("=" * 64)
    print(f"  held-out reviews {len(te):,}   base recall {y_te.mean():.3f}   fail rate {fail.mean():.3f}")
    print(f"\n  E2b — does forgetting help prediction?")
    print(f"    Model A (difficulty+ability, time-blind)  AUC = {aucA:.4f}")
    print(f"    Model B (+ forgetting features)           AUC = {aucB:.4f}")
    print(f"    ΔAUC = {aucB - aucA:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]   (Duolingo ΔAUC ≈ 0)")
    print(f"\n  Model B standardised coefficients (recall drivers):")
    for f, c in sorted(zip(fB, mB.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"    {f:<14} {c:+.3f}")
    print(f"\n  E10 — calibrated forgetting alarm:")
    print(f"    failure avg-precision = {fail_ap:.4f}  (chance = {fail.mean():.3f})")
    print(f"    best-F1 = {best['f1']:.3f}  precision {best['precision']:.3f}  recall {best['recall']:.3f}  "
          f"(warn when P(recall)<{best['warn_below']:.2f})")
    print(f"    ECE(calibrated) = {_ece(pcal, y_te):.4f}   Brier = {brier_score_loss(y_te, pcal):.4f}")
    print("    (ASSISTments alarm precision was capped ~0.36)")
    print("=" * 64)

    pd.DataFrame([{
        "auc_blind": round(aucA, 4), "auc_forget": round(aucB, 4),
        "delta_auc": round(aucB - aucA, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "fail_avgprec": round(fail_ap, 4), "alarm_bestF1": round(best["f1"], 3),
        "alarm_precision": round(best["precision"], 3), "alarm_recall": round(best["recall"], 3),
        "ece_cal": round(_ece(pcal, y_te), 4),
        **{f"coef_{f}": round(float(c), 3) for f, c in zip(fB, mB.coef_[0])},
    }]).to_csv(_BACKEND / "results/anki_prediction_v6.csv", index=False)


if __name__ == "__main__":
    main()
