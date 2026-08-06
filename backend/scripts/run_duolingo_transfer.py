#!/usr/bin/env python
"""
Phase 2 (v6) — Duolingo lexeme-transfer test (E8), forgetting-independent.

We showed the forgetting curve carries ~no signal on Duolingo (a difficulty prior
beats it).  Transfer asks a *different* question: does knowing morphologically
related words (sharing a `lemma`) help predict recall of a word — beyond the
word's own difficulty, the student's ability, and elapsed time?

Method — one interpretable logistic model over streaming, leakage-safe features
(all computed from strictly past interactions):
    own_lexeme_prior : train-population mean accuracy of this lexeme (difficulty)
    student_ability  : the student's running mean correctness so far
    log_gap + is_cold: forgetting proxy (days since this lexeme last seen)
    lemma_mastery    : student's running mean correctness on OTHER lexemes that
                       share this lexeme's lemma  ← the transfer signal

  Model A (baseline): difficulty + ability + forgetting
  Model B (transfer): + lemma_mastery
  E8 effect = held-out ΔAUC(B − A), paired bootstrap CI.  We also print the
  fitted coefficients so the difficulty/ability-dominates-forgetting story is
  visible in one place.

Evaluated on held-out users, on rows where lemma info exists (other_n > 0).
Output: results/duolingo_transfer_v6.csv
Usage:  python scripts/run_duolingo_transfer.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()


def add_features(df: pd.DataFrame, lexeme_prior: dict, global_prior: float) -> pd.DataFrame:
    """Streaming, past-only features (no leakage)."""
    df = df.sort_values(["student_id", "timestamp"]).reset_index(drop=True)
    gs = df.groupby("student_id")
    # student ability: correctness strictly before this row
    df["s_prev_correct"] = gs["correct"].cumsum() - df["correct"]
    df["s_prev_n"] = gs.cumcount()
    df["student_ability"] = np.where(df["s_prev_n"] > 0,
                                     df["s_prev_correct"] / df["s_prev_n"].clip(lower=1),
                                     global_prior)
    # per (student, lexeme) and (student, lemma) running counts (exclusive)
    gl = df.groupby(["student_id", "concept_label"])
    gm = df.groupby(["student_id", "lemma"])
    lex_c = gl["correct"].cumsum() - df["correct"]; lex_n = gl.cumcount()
    lem_c = gm["correct"].cumsum() - df["correct"]; lem_n = gm.cumcount()
    other_c = lem_c - lex_c; other_n = lem_n - lex_n
    df["other_n"] = other_n
    df["lemma_mastery"] = np.where(other_n > 0, other_c / other_n.clip(lower=1), global_prior)
    # forgetting proxy: gap since this lexeme last seen
    prev_ts = gl["timestamp"].shift(1)
    gap_days = (df["timestamp"] - prev_ts).dt.total_seconds() / 86400
    df["is_cold"] = prev_ts.isna().astype(float)
    df["log_gap"] = np.log1p(gap_days.fillna(0.0).clip(lower=0))
    df["own_lexeme_prior"] = df["concept_label"].map(lexeme_prior).fillna(global_prior)
    return df


def main():
    df = pd.read_csv(_BACKEND / "data/processed/duolingo_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    users = np.sort(df["student_id"].unique())
    n_train = int(len(users) * 0.8)
    train_ids = set(users[:n_train])
    is_train = df["student_id"].isin(train_ids)
    global_prior = float(df.loc[is_train, "correct"].mean())
    lexeme_prior = df.loc[is_train].groupby("concept_label")["correct"].mean().to_dict()

    log.info("Building leakage-safe streaming features over %d rows …", len(df))
    df = add_features(df, lexeme_prior, global_prior)
    df["is_train"] = df["student_id"].isin(train_ids)

    # transfer test population: rows where related-lemma info exists
    use = df[df["other_n"] > 0].copy()
    tr = use[use["is_train"]]; te = use[~use["is_train"]]
    log.info("Rows with lemma info: %d train, %d held-out (of %d total)", len(tr), len(te), len(df))

    base_feats = ["own_lexeme_prior", "student_ability", "log_gap", "is_cold"]
    full_feats = base_feats + ["lemma_mastery"]
    y_tr = tr["correct"].to_numpy(); y_te = te["correct"].to_numpy()

    def fit_auc(feats):
        m = LogisticRegression(max_iter=1000, C=1.0)
        m.fit(tr[feats].to_numpy(), y_tr)
        p = m.predict_proba(te[feats].to_numpy())[:, 1]
        return m, p, float(roc_auc_score(y_te, p))

    mA, pA, aucA = fit_auc(base_feats)
    mB, pB, aucB = fit_auc(full_feats)

    # paired bootstrap on ΔAUC
    rng = np.random.default_rng(0); n = len(y_te); deltas = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_te[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y_te[idx], pB[idx]) - roc_auc_score(y_te[idx], pA[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])

    print("\n" + "=" * 64)
    print("PHASE 2 — Duolingo lexeme-transfer test (E8)")
    print("=" * 64)
    print(f"  held-out rows (lemma info present): {len(te):,}   base recall {y_te.mean():.3f}")
    print(f"  Model A (difficulty+ability+forgetting)      AUC = {aucA:.4f}")
    print(f"  Model B (+ lemma_mastery / transfer)         AUC = {aucB:.4f}")
    print(f"  ΔAUC (transfer effect) = {aucB - aucA:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")
    verdict = "TRANSFER SIGNAL (CI excludes 0)" if lo > 0 else "no reliable transfer signal"
    print(f"  → {verdict}")
    print("\n  Model B coefficients (standardised sign check — what drives recall):")
    for f, c in zip(full_feats, mB.coef_[0]):
        print(f"    {f:<18} {c:+.4f}")
    print("=" * 64)

    pd.DataFrame([{
        "auc_base": round(aucA, 4), "auc_transfer": round(aucB, 4),
        "delta_auc": round(aucB - aucA, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "n_heldout": len(te), "verdict": verdict,
        **{f"coef_{f}": round(float(c), 4) for f, c in zip(full_feats, mB.coef_[0])},
    }]).to_csv(_BACKEND / "results/duolingo_transfer_v6.csv", index=False)


if __name__ == "__main__":
    main()
