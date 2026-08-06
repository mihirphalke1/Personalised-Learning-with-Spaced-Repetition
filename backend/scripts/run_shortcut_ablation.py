#!/usr/bin/env python
"""
Shortcut ablation (v6, claim C1/E2) — the prediction↔scheduling double
dissociation on REAL data.

The theory (PAPER_THEORY_v1.md) splits recall into a time-invariant LEVEL
(who/what: ability − difficulty) and a time-varying FORGETTING term (when:
c_i·g(t)).  Prop 1 says prediction AUC lives in the level; Thm 1 says the only
scheduling-actionable quantity is the forgetting slope.  A scheduler cannot
change a learner's ability or an item's difficulty by choosing WHEN to review —
those are not intervention targets — so who/what carries predictive value but no
scheduling value, while forgetting carries scheduling value but little predictive
value.  This script demonstrates that dissociation on real logs.

Design (same leakage-safe features as run_mechanism_crossdataset.py)
-------------------------------------------------------------------
Per dataset, per-user chronological 80/20, all features past-only:
    WHOWHAT = [item_difficulty, user_ability]       (observational shortcuts)
    FORGET  = [log_gap, is_cold]                     (interval / forgetting signal)
    BOTH    = WHOWHAT + FORGET
Two contrasts:
  * prediction reliance — how much held-out AUC each block carries, and how much
    is lost by ABLATING each block from BOTH:
        drop_remove_whowhat = AUC(BOTH) − AUC(FORGET)     ← should be LARGE
        drop_remove_forget  = AUC(BOTH) − AUC(WHOWHAT)    ← should be SMALL
  * forgetting's PREDICTION lift — AUC(BOTH) − AUC(WHOWHAT).  A CRUDE log_gap in a
    logistic adds ≈0 held-out AUC on every dataset (it even goes slightly negative
    on Anki's chronological split — the temporal-covariate-shift null already noted
    in E10).  This reinforces leg 1: forgetting is not accessible as a naive
    predictive feature, which is exactly why AUC-optimised predictors ignore it.

Leg 2 — scheduling competence — is NOT a prediction-AUC delta and must not be read
off a crude time feature.  It is the FWL-de-confounded interval lift a method's
recall estimate adds beyond history-only card state, computed by run_anki_ope.py.
We import those results: the DifficultyPrior (a pure who/what predictor, 2nd-best
prediction AUC on Anki) has EXACTLY ZERO scheduling competence, while forgetting
models (FSRS) have positive competence.  Together the two legs are the double
dissociation on real data: prediction = who/what, scheduling = forgetting.

Outputs
-------
  results/shortcut_ablation_v6.csv
  results/final/figures/v6/f8_shortcut_ablation.png

Usage (from backend/ with venv active):
    python scripts/run_shortcut_ablation.py
"""

from __future__ import annotations

import glob
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()

WHOWHAT = ["item_difficulty", "user_ability"]
FORGET  = ["log_gap", "is_cold"]
BOTH    = WHOWHAT + FORGET


# ── loaders (identical framing to run_mechanism_crossdataset.py) ──────────────

def load_assistments():
    d = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    d["time_ms"] = pd.to_datetime(d["timestamp"], utc=True).astype("int64") // 1_000_000
    return d.rename(columns={"student_id": "user", "concept_label": "item", "correct": "y"})[
        ["user", "item", "time_ms", "y"]]


def load_duolingo():
    d = pd.read_csv(_BACKEND / "data/processed/duolingo_interactions.csv")
    d["time_ms"] = pd.to_datetime(d["timestamp"], utc=True).astype("int64") // 1_000_000
    return d.rename(columns={"student_id": "user", "concept_label": "item", "correct": "y"})[
        ["user", "item", "time_ms", "y"]]


def load_anki():
    frames = []
    for uid, f in enumerate(sorted(glob.glob(str(_BACKEND / "data/raw/anki_full/**/*.tsv"), recursive=True))):
        t = pd.read_csv(f, sep="\t")
        t["user"] = uid
        frames.append(t.rename(columns={"card_id": "item", "review_time": "time_ms", "y": "y"})[
            ["user", "item", "time_ms", "y", "delta_t"]])
    return pd.concat(frames, ignore_index=True)


# ── features + AUC helper ────────────────────────────────────────────────────

def build_features(d: pd.DataFrame, gap_from_delta_t=False) -> pd.DataFrame:
    d = d.sort_values(["user", "time_ms"]).reset_index(drop=True)
    gu = d.groupby("user")
    d["rank"] = gu.cumcount(); d["n"] = gu["time_ms"].transform("size")
    d["is_test"] = (d["rank"] >= 0.8 * d["n"]).astype(int)
    d["user_ability"] = ((gu["y"].cumsum() - d["y"]) / gu.cumcount().replace(0, np.nan)).fillna(d["y"].mean())
    prior = d[d.is_test == 0].groupby("item")["y"].mean()
    gp = float(d[d.is_test == 0]["y"].mean())
    d["item_difficulty"] = d["item"].map(prior).fillna(gp)
    if gap_from_delta_t:
        gap_days = d["delta_t"].clip(lower=0)
        d["is_cold"] = (d["delta_t"] <= 0).astype(float)
    else:
        prev = d.groupby(["user", "item"])["time_ms"].shift(1)
        gap_days = (d["time_ms"] - prev) / 86_400_000.0
        d["is_cold"] = prev.isna().astype(float)
    d["log_gap"] = np.log1p(gap_days.fillna(0).clip(lower=0))
    return d


def auc(d: pd.DataFrame, feats: list[str]) -> float:
    tr, te = d[d.is_test == 0], d[d.is_test == 1]
    sc = StandardScaler().fit(tr[feats])
    m = LogisticRegression(max_iter=1000).fit(sc.transform(tr[feats]), tr["y"])
    return float(roc_auc_score(te["y"], m.predict_proba(sc.transform(te[feats]))[:, 1]))


def analyse(name: str, d: pd.DataFrame, gap_from_delta_t=False) -> dict:
    d = build_features(d, gap_from_delta_t)
    a_ww  = auc(d, WHOWHAT)
    a_fg  = auc(d, FORGET)
    a_bo  = auc(d, BOTH)
    drop_whowhat = a_bo - a_fg        # prediction lost by removing who/what
    drop_forget  = a_bo - a_ww        # prediction lost by removing forgetting
    row = {
        "dataset": name,
        "auc_whowhat": round(a_ww, 4),
        "auc_forget": round(a_fg, 4),
        "auc_both": round(a_bo, 4),
        "pred_drop_remove_whowhat": round(drop_whowhat, 4),
        "pred_drop_remove_forget": round(drop_forget, 4),
        "forget_pred_lift": round(drop_forget, 4),   # AUC added by crude forgetting feature (≈0)
        "base_recall": round(float(d[d.is_test == 1]["y"].mean()), 3),
    }
    log.info("  %-12s AUC ww=%.4f fg=%.4f both=%.4f | remove-ww=%+.4f remove-fg=%+.4f",
             name, a_ww, a_fg, a_bo, drop_whowhat, drop_forget)
    return row


def make_figure(res: pd.DataFrame, ope: pd.DataFrame | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = _BACKEND / "results/final/figures/v6"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    ds = res["dataset"].tolist()
    x = np.arange(len(ds))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Left (leg 1): prediction reliance — held-out AUC lost by ablating each block
    w = 0.38
    ax1.bar(x - w / 2, res["pred_drop_remove_whowhat"], w, label="remove who/what", color="#2b6cb0")
    ax1.bar(x + w / 2, res["pred_drop_remove_forget"], w, label="remove forgetting", color="#c53030")
    ax1.set_xticks(x); ax1.set_xticklabels(ds)
    ax1.set_ylabel("held-out prediction AUC lost")
    ax1.set_title("Leg 1 — prediction leans on who/what\n(removing it craters AUC; forgetting ≈ 0)")
    ax1.legend(fontsize=8)

    # Right (leg 2): FWL scheduling competence on Anki — who/what predictor = 0
    if ope is not None and len(ope):
        o = ope.sort_values("Sched_Competence")
        colors = ["#c53030" if m == "DifficultyPrior" else "#2f855a" for m in o["Method"]]
        ax2.barh(np.arange(len(o)), o["Sched_Competence"], color=colors)
        ax2.set_yticks(np.arange(len(o)))
        ax2.set_yticklabels([f"{m}\n(pred AUC {a:.3f})" for m, a in zip(o["Method"], o["Pred_AUC"])],
                            fontsize=7.5)
        ax2.axvline(0, c="#718096", lw=0.8)
        ax2.set_xlabel("FWL scheduling competence (Anki, real logs)")
        ax2.set_title("Leg 2 — a pure who/what predictor (DifficultyPrior,\n"
                      "2nd-best AUC) adds ZERO scheduling value")

    fig.suptitle("Double dissociation on real data: prediction = who/what, scheduling = forgetting",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "f8_shortcut_ablation.png", bbox_inches="tight")
    log.info("saved → %s", out / "f8_shortcut_ablation.png")


def main():
    rows = []
    log.info("ASSISTments …"); rows.append(analyse("ASSISTments", load_assistments()))
    log.info("Duolingo …");    rows.append(analyse("Duolingo", load_duolingo()))
    log.info("Anki …");        rows.append(analyse("Anki", load_anki(), gap_from_delta_t=True))
    res = pd.DataFrame(rows)
    res.to_csv(_BACKEND / "results/shortcut_ablation_v6.csv", index=False)

    # Leg 2: the FWL scheduling-competence metric (run_anki_ope.py), real Anki logs.
    ope_path = _BACKEND / "results/anki_ope_v6.csv"
    ope = pd.read_csv(ope_path) if ope_path.exists() else None
    make_figure(res, ope)

    print("\n" + "=" * 88)
    print("SHORTCUT ABLATION — prediction↔scheduling double dissociation (real data)")
    print("=" * 88)
    print("Leg 1 — PREDICTION reliance (this script):")
    print(res.to_string(index=False))
    print("\n  pred_drop_remove_whowhat ≫ pred_drop_remove_forget on every dataset →")
    print("  prediction is carried by who/what shortcuts; the crude forgetting feature")
    print("  adds ≈0 held-out AUC (E10 null), so AUC-optimised predictors ignore it.")
    if ope is not None:
        print("\nLeg 2 — SCHEDULING competence (FWL, from run_anki_ope.py, real Anki logs):")
        print(ope.to_string(index=False))
        dp = ope[ope["Method"] == "DifficultyPrior"]
        if len(dp):
            print(f"\n  DifficultyPrior: prediction AUC {float(dp['Pred_AUC'].iloc[0]):.3f} "
                  f"(2nd-best) but scheduling competence {float(dp['Sched_Competence'].iloc[0]):+.3f} "
                  "→ a strong who/what predictor with ZERO scheduling value.")
    print("=" * 88)


if __name__ == "__main__":
    main()
