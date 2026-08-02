#!/usr/bin/env python
"""
Phase 0 (v6, pivoted) — fit the v5 MemoryModel's hyperparameters per-dataset.

The off-the-shelf FSRS DSR underperforms on ASSISTments (fit_dsr.py: 0.557 vs the
v5 model's 0.627) because ASSISTments recall is difficulty-driven, not
forgetting-over-(synthetic)-time.  So rather than swap the memory backbone to
FSRS, we make the *v5 MemoryModel itself* fittable: its update rules are already
DSR-shaped (stability S, difficulty D, R(t)=exp(-ln2·t/S)); we just fit its ~9
hand-set hyperparameters by gradient descent on held-out recall.  This preserves
the ASSISTments strength AND gives the portability we actually wanted — re-fitting
the params to a new dataset re-scales the model to that dataset's time base (which
is what fixes the Duolingo saturation, v5 §16).

The differentiable replay mirrors `memory_model.py`'s update equations exactly,
using the same per-concept stats from `_build_concept_stats`, so the fitted params
transfer directly into `MemoryModel(concept_stats, MemoryParams(**fitted))`.
Fitting is per-(student, concept) trajectory (no cross-concept transfer — that is
a separate mechanism), so the replay is cheap and fully differentiable.

Outputs: results/memory_params_v6.json, results/memory_fit_eval_v6.csv
Usage:   python scripts/fit_memory_model.py [--epochs 400]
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

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.gmt_srs import GMTScheduler
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

_LN2 = math.log(2.0)
MAX_REVIEWS = 20
S_MIN, S_MAX = 0.1, 365.0
D_MIN, D_MAX = 0.05, 0.95

# fittable params (name → v5 default); fit in raw space, clamp in forward
PARAM_DEFAULTS = {
    "s0_correct": 2.0, "s0_incorrect": 0.3, "stability_growth": 2.5,
    "spacing_multiplier": 1.0, "d_growth_penalty": 0.30, "rt_weight": 0.15,
    "stability_decay": 0.25, "d_update_weight": 0.08, "d_mean_revert": 0.02,
}


def build_trajectories(df, stats):
    """(elapsed_days, correct, rt_z, mean_d0, valid) per (student, concept)≥2."""
    df = df.sort_values(["student_id", "concept_label", "timestamp"])
    E, C, Z, D0, V = [], [], [], [], []
    for (_, lbl), grp in df.groupby(["student_id", "concept_label"], sort=False):
        if len(grp) < 2 or lbl not in stats:
            continue
        st = stats[lbl]
        ts = grp["timestamp"].to_numpy()
        cr = grp["correct"].astype(int).to_numpy()
        rt = grp["response_time_ms"].astype(float).to_numpy()
        rtz = np.clip((rt - st.median_rt_ms) / (st.iqr_rt_ms + 1e-6), -3.0, 3.0)
        el = [0.0] + [max((ts[i] - ts[i - 1]) / np.timedelta64(1, "D"), 0.0) for i in range(1, len(grp))]
        el, cr, rtz = el[-MAX_REVIEWS:], cr[-MAX_REVIEWS:], rtz[-MAX_REVIEWS:]
        n = len(el); pad = MAX_REVIEWS - n
        E.append(list(el) + [0.0] * pad)
        C.append(list(cr) + [0] * pad)
        Z.append(list(rtz) + [0.0] * pad)
        D0.append(st.mean_d0)
        V.append([1] * n + [0] * pad)
    return (np.array(E, np.float32), np.array(C, np.float32), np.array(Z, np.float32),
            np.array(D0, np.float32), np.array(V, np.float32))


def replay(p, E, C, Z, D0, V):
    """Differentiable v5 MemoryModel replay → predicted R per position."""
    N, T = E.shape
    S = torch.ones(N); D = D0.clone()
    probs = torch.zeros(N, T); pmask = torch.zeros(N, T)
    growth = torch.clamp(p["stability_growth"], 0.1, 20.0)
    spac   = torch.clamp(p["spacing_multiplier"], 0.0, 10.0)
    dpen   = torch.clamp(p["d_growth_penalty"], 0.0, 0.99)
    rtw    = p["rt_weight"]
    decay  = torch.clamp(p["stability_decay"], 0.01, 0.99)
    duw    = p["d_update_weight"]; dmr = torch.clamp(p["d_mean_revert"], 0.0, 0.5)
    s0c = torch.clamp(p["s0_correct"], 0.1, 50.0); s0i = torch.clamp(p["s0_incorrect"], 0.05, 50.0)

    for t in range(T):
        v = V[:, t] > 0; c = C[:, t]
        if t == 0:
            s_init = torch.where(c > 0.5, s0c, s0i) * torch.clamp(1.0 - D0 * 0.4, 0.5, 1.0)
            S = torch.where(v, torch.clamp(s_init, S_MIN, S_MAX), S)
            D = torch.where(v, D0, D)
            continue
        R = torch.exp(-_LN2 * E[:, t] / torch.clamp(S, 1e-6, S_MAX))
        R = torch.clamp(R, 1e-6, 1 - 1e-6)
        probs[:, t] = R; pmask[:, t] = v.float()

        rt_factor = torch.clamp(torch.exp(-rtw * Z[:, t]), 0.5, 2.0)
        spacing = 1.0 + spac * (1.0 - R)
        d_factor = 1.0 - D * dpen
        S_corr = S * growth * spacing * rt_factor * d_factor
        S_inc  = S * decay
        S_new = torch.clamp(torch.where(c > 0.5, S_corr, S_inc), S_MIN, S_MAX)
        D_new = torch.clamp(D + duw * (0.5 - c) + dmr * (D0 - D), D_MIN, D_MAX)
        S = torch.where(v, S_new, S)
        D = torch.where(v, D_new, D)
    return probs, pmask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.01)
    args = ap.parse_args()
    results_dir = _BACKEND / "results"

    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    students = np.sort(df["student_id"].unique())
    n_train = max(1, int(len(students) * 0.8))
    train_ids = set(students[:n_train])
    train_df = df[df["student_id"].isin(train_ids)].copy()
    test_df  = df[~df["student_id"].isin(train_ids)].copy()
    stats = _build_concept_stats(train_df)

    log.info("Building trajectories …")
    E, C, Z, D0, V = build_trajectories(train_df, stats)
    log.info("  %d trajectories", len(E))
    Et, Ct, Zt, D0t, Vt = map(lambda a: torch.tensor(a), (E, C, Z, D0, V))

    params = {k: torch.tensor(float(v), requires_grad=True) for k, v in PARAM_DEFAULTS.items()}
    opt = torch.optim.Adam(list(params.values()), lr=args.lr)
    bce = torch.nn.BCELoss(reduction="none")
    log.info("Fitting v5 MemoryModel params (%d epochs) …", args.epochs)
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        probs, pmask = replay(params, Et, Ct, Zt, D0t, Vt)
        lm = bce(probs.clamp(1e-6, 1 - 1e-6), Ct)
        loss = (lm * pmask).sum() / pmask.sum()
        loss.backward(); opt.step()
        if ep % 50 == 0 or ep == 1:
            log.info("  epoch %3d/%d  train BCE=%.4f", ep, args.epochs, loss.item())

    fitted = {k: float(v.detach()) for k, v in params.items()}
    (results_dir / "memory_params_v6.json").write_text(json.dumps(fitted, indent=2))
    log.info("Saved → results/memory_params_v6.json\n  %s", fitted)

    # ── Held-out eval: fitted vs v5-default, with and without GAT transfer ───
    ck = torch.load(results_dir / "gat_encoder.pt", map_location="cpu", weights_only=False)
    emb = ck["embeddings"].numpy(); node_labels = list(ck["node_labels"])
    l2i = {l: i for i, l in enumerate(node_labels)}

    def auc(mp, lam):
        mm = MemoryModel(stats, mp)
        if lam > 0:
            GMTScheduler(mm, emb, l2i, transfer_lambda=lam)  # attaches transfer graph
            mm._params.transfer_lambda = lam
        return EvaluationHarness(mm).evaluate(test_df, warmup_frac=0.8).auc_roc

    default_mp = MemoryParams()
    fitted_mp  = MemoryParams(**fitted)
    rows = []
    for name, mp in [("v5-default", default_mp), ("fitted", fitted_mp)]:
        for lam in (0.0, 0.05):
            a = auc(mp, lam)
            rows.append({"model": name, "lambda": lam, "heldout_auc": round(a, 4)})
            log.info("  %-11s λ=%.2f  AUC=%.4f", name, lam, a)
    pd.DataFrame(rows).to_csv(results_dir / "memory_fit_eval_v6.csv", index=False)

    print("\n" + "=" * 56)
    print("PHASE 0 — fitted v5 MemoryModel (held-out AUC)")
    print("=" * 56)
    print(pd.DataFrame(rows).to_string(index=False))
    print("  (v5 published ref: 0.6269 at λ=0.05)")
    print("=" * 56)


if __name__ == "__main__":
    main()
