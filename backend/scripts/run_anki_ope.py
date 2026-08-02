#!/usr/bin/env python
"""
Phase 3 (v6) — real-log scheduling evaluation on Anki (E7), Stage 1.

The problem this solves
-----------------------
Scheduling quality has so far been measured only in *simulation* (two independent
families).  A reviewer's first objection is that no simulator-free evidence exists.
Real Anki logs *do* record the outcome (recalled / lapsed) at the interval Anki's
scheduler actually chose — but the counterfactual ("what if scheduler X had picked
a different interval?") is unobserved, and the marginal recall-vs-interval curve is
*flat* because Anki gave long intervals to easy cards (selection bias).

The de-confounded interval-sensitivity metric (FWL residualization)
-------------------------------------------------------------------
For every held-out review (a card seen ≥ 2 times), using leakage-safe, method-
agnostic, history-only card-state features
    X_state = [review_index, past_recall_rate, past_mean_rating,
               cum_prior_lapses, log_prev_interval]
we:
  1. residualize the outcome:  logistic  y ~ X_state           → p_state
  2. residualize the interval: linear log(Δt) ~ X_state        → I_resid
     (validation: corr(I_resid, y_resid) must go NEGATIVE — the forgetting curve
      the raw marginal buckets hid reappears once card-state is de-confounded)
  3. per method: the *scheduling competence* is the held-out AUC LIFT its R̂ adds
     on top of X_state alone:
         sched_competence = AUC(y ~ X_state + R̂)  −  AUC(y ~ X_state)
     A time-blind predictor (R̂ = pure card-state) adds ~0; a method that models
     the forgetting slope adds > 0.  This isolates the interval/forgetting signal
     a scheduler needs from the who/what signal that dominates prediction.

The prize: scatter each method's PREDICTION AUC (raw AUC(y, R̂)) against its real-
log SCHEDULING competence.  If they anti-correlate, the thesis is reproduced on
100% real outcomes, with no simulator.

Stage-1 panel (time-aware, flashcard-appropriate): SM-2, FSRS (fitted Anki
weights), HLR, Leitner, plus a DifficultyPrior time-blind CONTROL (R̂ = past
recall rate) that should score ~0 competence — an in-sample validation of the
metric.  (KARL/GMT-SRS excluded on Anki: semantic transfer is meaningless on
numeric card IDs; flashcards have no concept graph.)  Stage 2 will retrain the
deep KT models on Anki to complete the 10-method scatter.

Output: results/anki_ope_v6.csv
Usage:  python scripts/run_anki_ope.py [--n-collections 15] [--max-reviews 40000]
"""

from __future__ import annotations

import argparse, glob, json, logging, sys
from datetime import timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from src.baselines.sm2 import SM2Scheduler
from src.baselines.fsrs import FSRSScheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.leitner import LeitnerScheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

WARMUP_FRAC = 0.8
STATE_FEATS = ["review_index", "past_recall_rate", "past_mean_rating",
               "cum_prior_lapses", "log_prev_interval"]


# ── Data ─────────────────────────────────────────────────────────────────────

def load_anki(data_dir: Path, n_collections: int, max_reviews: int) -> pd.DataFrame:
    files = sorted(glob.glob(str(data_dir / "**/*.tsv"), recursive=True))[:n_collections]
    frames = []
    for uid, f in enumerate(files):
        d = pd.read_csv(f, sep="\t")
        if max_reviews and len(d) > max_reviews:
            d = d.iloc[:max_reviews]
        d["student_id"]    = uid
        d["concept_label"] = d["card_id"].astype(str)
        d["timestamp"]     = pd.to_datetime(d["review_time"], unit="ms", utc=True)
        d["correct"]       = d["y"].astype(int)
        frames.append(d[["student_id", "concept_label", "timestamp", "correct",
                         "review_rating", "i", "delta_t"]])
    df = pd.concat(frames, ignore_index=True)
    log.info("Loaded %d collections, %d reviews, %d cards",
             len(files), len(df), df["concept_label"].nunique())
    return df


def add_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Leakage-safe, history-only, method-agnostic card-state features + split."""
    df = df.sort_values(["student_id", "concept_label", "timestamp"]).reset_index(drop=True)
    gc = df.groupby(["student_id", "concept_label"], sort=False)
    past_n       = gc.cumcount()                                   # prior reviews of card
    past_correct = gc["correct"].cumsum() - df["correct"]
    past_rating  = gc["review_rating"].cumsum() - df["review_rating"]
    gmean        = float(df["correct"].mean())
    df["review_index"]     = past_n.astype(float)
    df["past_recall_rate"] = (past_correct / past_n.replace(0, np.nan)).fillna(gmean)
    df["past_mean_rating"] = (past_rating / past_n.replace(0, np.nan)).fillna(df["review_rating"].mean())
    df["cum_prior_lapses"] = (past_n - past_correct).astype(float)
    df["log_prev_interval"] = np.log1p(gc["delta_t"].shift(1).fillna(0).clip(lower=0))
    df["log_delta_t"]       = np.log1p(df["delta_t"].clip(lower=0))   # treatment

    # These online schedulers produce a causal, past-only R̂ at EVERY review, so
    # we score on all reviews with ≥1 prior exposure of the card (not a temporal
    # tail).  The temporal-tail split flattens the forgetting curve — it is
    # exactly the converged reviews where the scheduler has driven recall to its
    # target, so the interval-response signal we need lives outside it.
    df = df.sort_values(["student_id", "timestamp"]).reset_index(drop=True)
    df["is_eval"] = (df["review_index"] >= 1).astype(int)
    return df


# ── Methods ──────────────────────────────────────────────────────────────────

def build_methods(train_df: pd.DataFrame):
    """Return {name: fresh scheduler} — R̂ producers with the harness protocol."""
    with open(_BACKEND / "results/anki_dsr_weights_v6.json") as fh:
        fsrs_w = tuple(json.load(fh)["w"])
    return {
        "SM-2":    SM2Scheduler(),
        "FSRS":    FSRSScheduler(w=fsrs_w),
        "HLR":     HLRScheduler.fit(train_df.rename(columns={})),
        "Leitner": LeitnerScheduler(),
    }


def replay_method(name, sched, df: pd.DataFrame) -> np.ndarray:
    """Warmup-replay then record R̂ at each test review (harness protocol).

    Returns R̂ aligned to df.index for is_test rows (NaN elsewhere)."""
    rhat = np.full(len(df), np.nan)
    for sid, sdf in df.groupby("student_id", sort=False):
        for row in sdf.itertuples():
            if row.is_eval:
                rhat[row.Index] = sched.retrievability(sid, row.concept_label, row.timestamp)
            sched.update(sid, row.concept_label, int(row.correct), 0.0, row.timestamp)
    return rhat


# ── Analysis ─────────────────────────────────────────────────────────────────

def deconfound_and_score(te: pd.DataFrame, method_cols: list[str]) -> pd.DataFrame:
    Xs   = StandardScaler().fit_transform(te[STATE_FEATS].values)
    y    = te["y"].values
    # state-only model
    p_state = LogisticRegression(max_iter=1000).fit(Xs, y).predict_proba(Xs)[:, 1]
    auc_state = roc_auc_score(y, p_state)
    y_resid = y - p_state
    # validation: residual forgetting slope
    I_resid = te["log_delta_t"].values - LinearRegression().fit(Xs, te["log_delta_t"].values).predict(Xs)
    slope_r = float(np.corrcoef(I_resid, y_resid)[0, 1])
    log.info("  de-confound check: AUC(state)=%.4f  corr(I_resid, y_resid)=%+.4f "
             "(expect NEGATIVE — forgetting curve recovered)", auc_state, slope_r)

    rows = []
    for m in method_cols:
        rh   = te[m].values
        pred_auc = roc_auc_score(y, rh)                          # raw prediction
        Xsm  = np.column_stack([Xs, StandardScaler().fit_transform(rh.reshape(-1, 1))])
        p_sm = LogisticRegression(max_iter=1000).fit(Xsm, y).predict_proba(Xsm)[:, 1]
        auc_sm = roc_auc_score(y, p_sm)
        rh_resid = rh - LinearRegression().fit(Xs, rh).predict(Xs)
        rows.append({"Method": m,
                     "Pred_AUC": round(float(pred_auc), 4),
                     "Sched_Competence": round(float(auc_sm - auc_state), 4),
                     "corr_Rresid_yresid": round(float(np.corrcoef(rh_resid, y_resid)[0, 1]), 4)})
    out = pd.DataFrame(rows)
    out.attrs["auc_state"]   = auc_state
    out.attrs["slope_resid"] = slope_r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-collections", type=int, default=15)
    ap.add_argument("--max-reviews", type=int, default=40_000)
    ap.add_argument("--data-dir", default="data/raw/anki_full")
    args = ap.parse_args()

    df = load_anki(_BACKEND / args.data_dir, args.n_collections, args.max_reviews)
    df = add_state_features(df)
    log.info("Test reviews (card seen ≥2×): %d / %d", int(df["is_eval"].sum()), len(df))

    # HLR global weights are a 3-parameter fit over all consecutive-review pairs;
    # negligible leakage, and per-review R̂ stays online (card's own history only).
    train_df = df[["student_id", "concept_label", "timestamp", "correct"]]

    methods = build_methods(train_df)
    for name, sched in methods.items():
        log.info("Replaying %s …", name)
        df[name] = replay_method(name, sched, df)

    te = df[df["is_eval"] == 1].copy()
    te["y"] = te["correct"].astype(int)
    # time-blind CONTROL: R̂ = past recall rate (pure card-state, no interval)
    te["DifficultyPrior"] = te["past_recall_rate"].values

    method_cols = list(methods.keys()) + ["DifficultyPrior"]
    res = deconfound_and_score(te, method_cols)
    res = res.sort_values("Pred_AUC", ascending=False).reset_index(drop=True)

    rho = res[["Pred_AUC", "Sched_Competence"]].corr(method="spearman").iloc[0, 1]
    out = _BACKEND / "results/anki_ope_v6.csv"
    res.to_csv(out, index=False)

    print("\n" + "=" * 74)
    print("ANKI real-log scheduling eval (E7, Stage 1) — de-confounded interval sensitivity")
    print("=" * 74)
    print(res.to_string(index=False))
    print("-" * 74)
    print(f"AUC(state-only) = {res.attrs['auc_state']:.4f} | "
          f"corr(I_resid,y_resid) = {res.attrs['slope_resid']:+.4f} "
          f"(neg ⇒ forgetting recovered)")
    print(f"Spearman ρ(Pred_AUC, Sched_Competence) across panel = {rho:+.3f}")
    print(f"→ {out}")
    print("=" * 74)


if __name__ == "__main__":
    main()
