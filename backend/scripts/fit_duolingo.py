#!/usr/bin/env python
"""
Phase 2 (v6) — fit the memory model on Duolingo real timestamps (focused pass).

Context (measured, scripts/inspect):
  * Real timestamps, 2.24M interactions, 15k users, 2,837 lexemes, recall 92.6%.
  * BUT the forgetting signal is weak: recall drops only 93%→90% from <15min to
    >7 days; Spearman(gap, correct) = −0.02; warm-start recall ≈ cold-start recall.
  * 40% of interactions are cold-starts; 68% of repeat reviews are within 2.4h.

So this is an honest pass, not a hero run.  Two things it establishes:
  (1) Portability — the v5 memory params (s_min=0.1 day) *saturate* on Duolingo's
      sub-hour gaps (R≈1); re-fitting with a rescaled time base (s_min≈1 min) is
      the concrete "fitted DSR ports across time scales" demonstration, even if
      the absolute number stays modest.
  (2) An honest ceiling — with cold-start handled by a per-lexeme difficulty prior,
      we report warm-start vs overall AUC so we can see exactly how much the
      forgetting curve adds *over a difficulty prior* (expected: little, given the
      weak signal — which is itself the result).

Compared: fitted memory model · v5-default (saturated) · difficulty-prior baseline.

Outputs: results/memory_params_duolingo_v6.json, results/duolingo_fit_eval_v6.csv
Usage:   python scripts/fit_duolingo.py [--epochs 300] [--fit-traj 60000]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

_LN2 = math.log(2.0)
MAX_REVIEWS = 30
S_MAX = 365.0
D_MIN, D_MAX = 0.05, 0.95
DUOLINGO_S_MIN = 0.0007   # ~1 minute (day units) — rescaled to Duolingo's time base

PARAM_DEFAULTS = {
    "s0_correct": 1.0, "s0_incorrect": 0.1, "stability_growth": 2.0,
    "spacing_multiplier": 1.0, "d_growth_penalty": 0.30,
    "stability_decay": 0.25, "d_update_weight": 0.08, "d_mean_revert": 0.02,
}


def build_trajectories(df, stats, max_traj=None, seed=0):
    df = df.sort_values(["student_id", "concept_label", "timestamp"])
    groups = list(df.groupby(["student_id", "concept_label"], sort=False))
    if max_traj and len(groups) > max_traj:
        rng = np.random.default_rng(seed)
        groups = [groups[i] for i in rng.choice(len(groups), max_traj, replace=False)]
    E, C, D0, V = [], [], [], []
    for (_, lbl), grp in groups:
        if len(grp) < 2 or lbl not in stats:
            continue
        ts = grp["timestamp"].to_numpy(); cr = grp["correct"].astype(int).to_numpy()
        el = [0.0] + [max((ts[i] - ts[i - 1]) / np.timedelta64(1, "D"), 0.0) for i in range(1, len(grp))]
        el, cr = el[-MAX_REVIEWS:], cr[-MAX_REVIEWS:]
        n = len(el); pad = MAX_REVIEWS - n
        E.append(list(el) + [0.0] * pad); C.append(list(cr) + [0] * pad)
        D0.append(stats[lbl].mean_d0); V.append([1] * n + [0] * pad)
    return (np.array(E, np.float32), np.array(C, np.float32),
            np.array(D0, np.float32), np.array(V, np.float32))


def replay(p, E, C, D0, V, s_min):
    N, T = E.shape
    S = torch.ones(N); D = D0.clone()
    probs = torch.zeros(N, T); pmask = torch.zeros(N, T)
    growth = torch.clamp(p["stability_growth"], 0.1, 50.0)
    spac = torch.clamp(p["spacing_multiplier"], 0.0, 10.0)
    dpen = torch.clamp(p["d_growth_penalty"], 0.0, 0.99)
    decay = torch.clamp(p["stability_decay"], 0.01, 0.99)
    duw = p["d_update_weight"]; dmr = torch.clamp(p["d_mean_revert"], 0.0, 0.5)
    s0c = torch.clamp(p["s0_correct"], s_min, 50.0); s0i = torch.clamp(p["s0_incorrect"], s_min, 50.0)
    for t in range(T):
        v = V[:, t] > 0; c = C[:, t]
        if t == 0:
            s_init = torch.where(c > 0.5, s0c, s0i) * torch.clamp(1.0 - D0 * 0.4, 0.5, 1.0)
            S = torch.where(v, torch.clamp(s_init, s_min, S_MAX), S); D = torch.where(v, D0, D)
            continue
        R = torch.clamp(torch.exp(-_LN2 * E[:, t] / torch.clamp(S, 1e-6, S_MAX)), 1e-6, 1 - 1e-6)
        probs[:, t] = R; pmask[:, t] = v.float()
        spacing = 1.0 + spac * (1.0 - R); d_factor = 1.0 - D * dpen
        S_corr = S * growth * spacing * d_factor; S_inc = S * decay
        S_new = torch.clamp(torch.where(c > 0.5, S_corr, S_inc), s_min, S_MAX)
        D_new = torch.clamp(D + duw * (0.5 - c) + dmr * (D0 - D), D_MIN, D_MAX)
        S = torch.where(v, S_new, S); D = torch.where(v, D_new, D)
    return probs, pmask


def eval_heldout(mm, test_df, cold_prior, global_prior):
    """Custom held-out eval with cold-start prior; returns (R, y, is_warm)."""
    R_all, y_all, warm_all = [], [], []
    for uid, sdf in test_df.groupby("student_id", sort=False):
        sdf = sdf.sort_values("timestamp"); n = len(sdf)
        k = max(1, int(n * 0.8))
        for row in sdf.iloc[:k].itertuples(index=False):
            mm.update(int(row.student_id), str(row.concept_label), int(row.correct),
                      float(row.response_time_ms), row.timestamp)
        for row in sdf.iloc[k:].itertuples(index=False):
            st = mm.get_state(int(row.student_id), str(row.concept_label))
            if st.last_reviewed is None:                       # cold-start
                R = cold_prior.get(str(row.concept_label), global_prior); warm = 0
            else:
                R = mm.retrievability(int(row.student_id), str(row.concept_label), row.timestamp); warm = 1
            R_all.append(R); y_all.append(int(row.correct)); warm_all.append(warm)
            mm.update(int(row.student_id), str(row.concept_label), int(row.correct),
                      float(row.response_time_ms), row.timestamp)
    return np.array(R_all), np.array(y_all), np.array(warm_all)


def _auc(R, y, mask=None):
    if mask is not None:
        R, y = R[mask], y[mask]
    return float(roc_auc_score(y, R)) if len(np.unique(y)) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--fit-traj", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eval-users", type=int, default=3000, help="cap held-out users for speed")
    args = ap.parse_args()
    results_dir = _BACKEND / "results"

    df = pd.read_csv(_BACKEND / "data/processed/duolingo_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    users = np.sort(df["student_id"].unique())
    n_train = int(len(users) * 0.8)
    train_ids = set(users[:n_train])
    train_df = df[df["student_id"].isin(train_ids)].copy()
    test_ids = users[n_train:][:args.eval_users]
    test_df = df[df["student_id"].isin(set(test_ids))].copy()
    stats = _build_concept_stats(train_df)
    cold_prior = {l: s.mean_accuracy for l, s in stats.items()}
    global_prior = float(train_df["correct"].mean())

    log.info("Building fit trajectories (subsample %d) …", args.fit_traj)
    E, C, D0, V = build_trajectories(train_df, stats, max_traj=args.fit_traj)
    log.info("  %d trajectories", len(E))
    Et, Ct, D0t, Vt = map(torch.tensor, (E, C, D0, V))

    params = {k: torch.tensor(float(v), requires_grad=True) for k, v in PARAM_DEFAULTS.items()}
    opt = torch.optim.Adam(list(params.values()), lr=args.lr)
    bce = torch.nn.BCELoss(reduction="none")
    log.info("Fitting on Duolingo (s_min=%.4g day ≈ %.1f min) …", DUOLINGO_S_MIN, DUOLINGO_S_MIN * 1440)
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        probs, pmask = replay(params, Et, Ct, D0t, Vt, DUOLINGO_S_MIN)
        loss = (bce(probs.clamp(1e-6, 1 - 1e-6), Ct) * pmask).sum() / pmask.sum()
        loss.backward(); opt.step()
        if ep % 50 == 0 or ep == 1:
            log.info("  epoch %3d/%d  train BCE=%.4f", ep, args.epochs, loss.item())
    fitted = {k: float(v.detach()) for k, v in params.items()}
    (results_dir / "memory_params_duolingo_v6.json").write_text(json.dumps(
        {**fitted, "s_min": DUOLINGO_S_MIN}, indent=2))
    log.info("Fitted: %s", {k: round(v, 3) for k, v in fitted.items()})

    # ── Held-out eval: fitted (rescaled) vs v5-default (saturated) vs prior ──
    log.info("Evaluating on %d held-out users …", len(test_ids))
    fitted_mp  = MemoryParams(**fitted, rt_weight=0.0, s_min=DUOLINGO_S_MIN, transfer_lambda=0.0)
    default_mp = MemoryParams(transfer_lambda=0.0)   # v5 defaults, s_min=0.1
    rows = []
    y_ref = warm_ref = None
    for name, mp in [("fitted(rescaled)", fitted_mp), ("v5-default(saturated)", default_mp)]:
        R, y, warm = eval_heldout(MemoryModel(stats, mp), test_df, cold_prior, global_prior)
        y_ref, warm_ref = y, warm   # identical across models (same test items/order)
        rows.append({"model": name, "AUC_all": round(_auc(R, y), 4),
                     "AUC_warm": round(_auc(R, y, warm == 1), 4),
                     "warm_frac": round(float((warm == 1).mean()), 3)})
        log.info("  %-22s AUC_all=%.4f  AUC_warm=%.4f", name, rows[-1]["AUC_all"], rows[-1]["AUC_warm"])

    # difficulty-prior baseline (no forgetting model at all) — per-lexeme mean
    # accuracy, aligned to the same eval order as y_ref/warm_ref.
    Rprior = np.array([cold_prior.get(l, global_prior) for l in _eval_labels(test_df)])
    rows.append({"model": "difficulty-prior", "AUC_all": round(_auc(Rprior, y_ref), 4),
                 "AUC_warm": round(_auc(Rprior, y_ref, warm_ref == 1), 4),
                 "warm_frac": round(float((warm_ref == 1).mean()), 3)})
    log.info("  %-22s AUC_all=%.4f  AUC_warm=%.4f", "difficulty-prior", rows[-1]["AUC_all"], rows[-1]["AUC_warm"])

    res = pd.DataFrame(rows)
    res.to_csv(results_dir / "duolingo_fit_eval_v6.csv", index=False)
    print("\n" + "=" * 62)
    print("PHASE 2 — Duolingo memory-model fit (held-out AUC)")
    print("=" * 62)
    print(res.to_string(index=False))
    print(f"  base recall {global_prior:.3f} · cold-start ~40% · weak forgetting signal")
    print("=" * 62)


def _eval_labels(test_df):
    labels = []
    for _, sdf in test_df.groupby("student_id", sort=False):
        sdf = sdf.sort_values("timestamp"); k = max(1, int(len(sdf) * 0.8))
        labels.extend(str(l) for l in sdf.iloc[k:]["concept_label"])
    return labels


if __name__ == "__main__":
    main()
