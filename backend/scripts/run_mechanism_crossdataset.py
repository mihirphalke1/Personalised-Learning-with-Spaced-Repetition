#!/usr/bin/env python
"""
v6 consolidation — unified who/what/forgetting analysis across datasets.

Computes the SAME standardised logistic model on ASSISTments, Duolingo, and Anki
(the three datasets with repeated item exposure, so an item-forgetting gap is
meaningful), so the coefficients are directly comparable for the mechanism figure.

Leakage-safe features (per-user chronological 80/20, all past-only):
    item_difficulty : train-population mean correctness of the item
    user_ability    : the user's running mean correctness
    log_gap         : log1p(days since this item was last seen)   ← forgetting
    is_cold         : first exposure of this item for this user
  Model A (who/what): item_difficulty + user_ability
  Model B (+forget) : + log_gap + is_cold
Reports standardised coefficients, AUC(A), AUC(B), ΔAUC.

Output: results/mechanism_crossdataset_v6.csv
"""

from __future__ import annotations

import glob, logging, sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()


def load_assistments():
    d = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    d["time_ms"] = pd.to_datetime(d["timestamp"], utc=True).astype("int64") // 1_000_000
    return d.rename(columns={"student_id": "user", "concept_label": "item", "correct": "y"})[["user", "item", "time_ms", "y"]]


def load_duolingo():
    d = pd.read_csv(_BACKEND / "data/processed/duolingo_interactions.csv")
    d["time_ms"] = pd.to_datetime(d["timestamp"], utc=True).astype("int64") // 1_000_000
    return d.rename(columns={"student_id": "user", "concept_label": "item", "correct": "y"})[["user", "item", "time_ms", "y"]]


def load_anki():
    frames = []
    for uid, f in enumerate(sorted(glob.glob(str(_BACKEND / "data/raw/anki_full/**/*.tsv"), recursive=True))):
        t = pd.read_csv(f, sep="\t")
        t["user"] = uid
        frames.append(t.rename(columns={"card_id": "item", "review_time": "time_ms", "y": "y"})[
            ["user", "item", "time_ms", "y", "delta_t"]])
    return pd.concat(frames, ignore_index=True)


def analyse(name, d, gap_from_delta_t=False):
    d = d.sort_values(["user", "time_ms"]).reset_index(drop=True)
    gu = d.groupby("user")
    d["rank"] = gu.cumcount(); d["n"] = gu["time_ms"].transform("size")
    d["is_test"] = (d["rank"] >= 0.8 * d["n"]).astype(int)
    d["user_ability"] = ((gu["y"].cumsum() - d["y"]) / gu.cumcount().replace(0, np.nan)).fillna(d["y"].mean())
    prior = d[d.is_test == 0].groupby("item")["y"].mean()
    gp = float(d[d.is_test == 0]["y"].mean())
    d["item_difficulty"] = d["item"].map(prior).fillna(gp)
    if gap_from_delta_t:
        gap_days = d["delta_t"].clip(lower=0); d["is_cold"] = (gap_days.isna() | (d.get("i", 1) <= 1)).astype(float)
        d["is_cold"] = (d["delta_t"] <= 0).astype(float)
    else:
        gi = d.groupby(["user", "item"])
        prev = gi["time_ms"].shift(1)
        gap_days = (d["time_ms"] - prev) / 86_400_000.0
        d["is_cold"] = prev.isna().astype(float)
    d["log_gap"] = np.log1p(gap_days.fillna(0).clip(lower=0))
    tr, te = d[d.is_test == 0], d[d.is_test == 1]
    ytr, yte = tr["y"].to_numpy(), te["y"].to_numpy()

    def au(feats):
        sc = StandardScaler().fit(tr[feats]); m = LogisticRegression(max_iter=1000).fit(sc.transform(tr[feats]), ytr)
        return float(roc_auc_score(yte, m.predict_proba(sc.transform(te[feats]))[:, 1])), dict(zip(feats, m.coef_[0]))

    whatwho = ["item_difficulty", "user_ability"]
    full = whatwho + ["log_gap", "is_cold"]
    aDiff, _ = au(["item_difficulty"]); aA, _ = au(whatwho); aB, cB = au(full)
    log.info("  %-12s AUC_diff=%.4f  AUC_whowhat=%.4f  AUC_+forget=%.4f  ΔAUC=%+.4f",
             name, aDiff, aA, aB, aB - aA)
    return {"dataset": name, "auc_difficulty_only": round(aDiff, 4),
            "auc_whowhat": round(aA, 4), "auc_forget": round(aB, 4),
            "delta_auc": round(aB - aA, 4), "base_recall": round(float(yte.mean()), 3),
            **{f"coef_{k}": round(float(v), 3) for k, v in cB.items()}}


def main():
    rows = []
    log.info("ASSISTments …"); rows.append(analyse("ASSISTments", load_assistments()))
    log.info("Duolingo …");    rows.append(analyse("Duolingo", load_duolingo()))
    log.info("Anki …");        rows.append(analyse("Anki", load_anki(), gap_from_delta_t=True))
    res = pd.DataFrame(rows)
    res.to_csv(_BACKEND / "results/mechanism_crossdataset_v6.csv", index=False)
    print("\n" + "=" * 78)
    print("v6 — who/what/forgetting standardised coefficients (item-repeat datasets)")
    print("=" * 78)
    print(res.to_string(index=False))
    print("=" * 78)


if __name__ == "__main__":
    main()
