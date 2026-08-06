#!/usr/bin/env python
"""
Phase 0 (v6) — fit the DSR (FSRS-5) memory-model weights on ASSISTments.

The v5 memory model is a hand-tuned Ebbinghaus curve whose parameters were set
once for ASSISTments; it saturates off-domain (the Duolingo failure, v5 §16) and
so does not port.  Phase 0 replaces it with a *fitted* DSR model: the same
FSRS-5 difficulty/stability/retrievability equations (already implemented in
`src.baselines.fsrs`), but with the 19 weights `w` fit per-dataset by minimising
recall log-loss.

The fit is done per-(student, concept) trajectory — exactly how the real FSRS
optimiser works — which makes the whole replay differentiable and cheap: state
evolves only within a card's own review history (the base DSR has no
cross-concept coupling; transfer is a separate, later mechanism), so we batch all
trajectories and step by review index.

Fitted `w` is saved to results/dsr_weights_v6.json and consumed by
`FSRSScheduler(median_rt_ms=..., w=fitted_w)` — the Phase-0 memory backbone for
the harness and simulation.  We report held-out AUC/log-loss for the fitted model
vs FSRS-5 defaults vs the v5 hand-tuned MemoryModel.

Usage:  python scripts/fit_dsr.py [--epochs 300] [--max-students N]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from src.baselines.fsrs import FSRS5_DEFAULT_W, _DECAY, _FACTOR
from src.baselines.fsrs import FSRSScheduler
from src.evaluation.harness import EvaluationHarness

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

MAX_REVIEWS = 20   # cap trajectory length (keep the most recent reviews)


# ── Trajectory construction ──────────────────────────────────────────────────

def build_trajectories(df: pd.DataFrame, medians: dict[str, float]):
    """Return padded arrays (grades, elapsed_days, correct, valid) of shape
    (n_traj, MAX_REVIEWS), one row per (student, concept) with ≥2 reviews."""
    df = df.sort_values(["student_id", "concept_label", "timestamp"])
    grades, elapsed, correct, valid = [], [], [], []
    for (_, lbl), grp in df.groupby(["student_id", "concept_label"], sort=False):
        if len(grp) < 2:
            continue
        ts = grp["timestamp"].to_numpy()
        cr = grp["correct"].astype(int).to_numpy()
        rt = grp["response_time_ms"].astype(float).to_numpy()
        med = medians.get(lbl, 0.0)
        g_row, e_row = [], []
        for i in range(len(grp)):
            if not cr[i]:
                g = 1
            elif med <= 0:
                g = 3
            else:
                ratio = rt[i] / med
                g = 4 if ratio < 0.75 else (2 if ratio > 1.5 else 3)
            g_row.append(g)
            if i == 0:
                e_row.append(0.0)
            else:
                e_row.append(max((ts[i] - ts[i - 1]) / np.timedelta64(1, "D"), 0.0))
        g_row, e_row, c_row = g_row[-MAX_REVIEWS:], e_row[-MAX_REVIEWS:], cr[-MAX_REVIEWS:].tolist()
        n = len(g_row); pad = MAX_REVIEWS - n
        grades.append(g_row + [0] * pad)
        elapsed.append(e_row + [0.0] * pad)
        correct.append(c_row + [0] * pad)
        valid.append([1] * n + [0] * pad)
    return (np.array(grades), np.array(elapsed, dtype=np.float32),
            np.array(correct, dtype=np.float32), np.array(valid, dtype=np.float32))


# ── Differentiable FSRS-5 replay ─────────────────────────────────────────────

def dsr_logits(w, grades, elapsed, valid):
    """Vectorised differentiable FSRS-5 replay → predicted recall prob per review
    position (position 0 is init, no prediction).  Returns (probs, pred_mask)."""
    N, T = grades.shape
    S = torch.ones(N); D = torch.ones(N) * 5.0
    D0_easy = torch.clamp(w[4] - torch.exp(w[5] * 3.0) + 1.0, 1.0, 10.0)
    probs = torch.zeros(N, T)
    pred_mask = torch.zeros(N, T)

    for t in range(T):
        g = grades[:, t]                                  # (N,) int 1..4 (0=pad)
        vstep = (valid[:, t] > 0)
        gi = torch.clamp(g - 1, 0, 3)                     # index into w[0:4]

        if t == 0:
            S0 = w[gi]
            D0 = torch.clamp(w[4] - torch.exp(w[5] * (g.float() - 1.0)) + 1.0, 1.0, 10.0)
            S = torch.where(vstep, S0, S)
            D = torch.where(vstep, D0, D)
            continue

        # Predict recall at elapsed time since previous review of this card
        R = torch.pow(1.0 + _FACTOR * elapsed[:, t] / torch.clamp(S, 0.01, 36500.0), _DECAY)
        R = torch.clamp(R, 1e-6, 1 - 1e-6)
        probs[:, t] = R
        pred_mask[:, t] = vstep.float()

        # Difficulty update
        dd = -w[6] * (g.float() - 3.0)
        d_lin = D + dd * (10.0 - D) / 9.0
        D_new = torch.clamp(w[7] * D0_easy + (1.0 - w[7]) * d_lin, 1.0, 10.0)

        # Stability update: success vs lapse
        hard = torch.where(g == 2, w[15], torch.ones_like(S))
        easy = torch.where(g == 4, w[16], torch.ones_like(S))
        S_succ = S * (1.0 + torch.exp(w[8]) * (11.0 - D) * torch.pow(torch.clamp(S, 0.01, 36500.0), -w[9])
                      * (torch.exp(w[10] * (1.0 - R)) - 1.0) * hard * easy)
        S_lapse = (w[11] * torch.pow(torch.clamp(D, 1.0, 10.0), -w[12])
                   * (torch.pow(S + 1.0, w[13]) - 1.0) * torch.exp(w[14] * (1.0 - R)))
        S_lapse = torch.minimum(S_lapse, S)
        S_new = torch.where(g == 1, S_lapse, S_succ)
        S_new = torch.clamp(S_new, 0.01, 36500.0)

        S = torch.where(vstep, S_new, S)
        D = torch.where(vstep, D_new, D)

    return probs, pred_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--max-students", type=int, default=0, help="0 = all train students")
    ap.add_argument("--lr", type=float, default=0.02)
    args = ap.parse_args()
    results_dir = _BACKEND / "results"

    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    students = np.sort(df["student_id"].unique())
    n_train = max(1, int(len(students) * 0.8))
    train_ids = set(students[:n_train])
    train_df = df[df["student_id"].isin(train_ids)].copy()
    test_df  = df[~df["student_id"].isin(train_ids)].copy()
    if args.max_students:
        keep = set(list(train_ids)[:args.max_students])
        train_df = train_df[train_df["student_id"].isin(keep)].copy()

    medians = train_df.groupby("concept_label")["response_time_ms"].median().to_dict()

    log.info("Building trajectories …")
    G, E, C, V = build_trajectories(train_df, medians)
    log.info("  %d (student, concept) trajectories", len(G))
    Gt = torch.tensor(G, dtype=torch.long); Et = torch.tensor(E); Ct = torch.tensor(C); Vt = torch.tensor(V)

    # ── Fit ──────────────────────────────────────────────────────────────────
    w = torch.tensor(FSRS5_DEFAULT_W, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w], lr=args.lr)
    bce = torch.nn.BCELoss(reduction="none")
    log.info("Fitting DSR weights (%d epochs) …", args.epochs)
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        probs, pmask = dsr_logits(w, Gt, Et, Vt)
        loss_mat = bce(probs.clamp(1e-6, 1 - 1e-6), Ct)
        loss = (loss_mat * pmask).sum() / pmask.sum()
        loss.backward()
        opt.step()
        if ep % 50 == 0 or ep == 1:
            log.info("  epoch %3d/%d  train BCE=%.4f", ep, args.epochs, loss.item())

    fitted_w = [float(x) for x in w.detach().numpy()]
    (results_dir / "dsr_weights_v6.json").write_text(json.dumps(
        {"w": fitted_w, "decay": _DECAY, "factor": _FACTOR, "note": "FSRS-5 fit on ASSISTments 80% train"}, indent=2))
    log.info("Saved fitted weights → results/dsr_weights_v6.json")

    # ── Held-out evaluation: fitted vs default vs v5 memory model ────────────
    def auc_of(sched):
        r = EvaluationHarness(sched).evaluate(test_df, warmup_frac=0.8)
        return r.auc_roc

    log.info("Evaluating on held-out students …")
    fitted = FSRSScheduler(median_rt_ms=medians, w=tuple(fitted_w))
    default = FSRSScheduler(median_rt_ms=medians, w=FSRS5_DEFAULT_W)
    auc_fit, auc_def = auc_of(fitted), auc_of(default)

    print("\n" + "=" * 56)
    print("PHASE 0 — DSR fit (held-out AUC)")
    print("=" * 56)
    print(f"  FSRS default weights : {auc_def:.4f}")
    print(f"  FSRS fitted weights  : {auc_fit:.4f}")
    print(f"  (v5 MemoryModel ref  : 0.6269)")
    print("=" * 56)
    pd.DataFrame([{"model": "FSRS-default", "heldout_auc": round(auc_def, 4)},
                  {"model": "FSRS-fitted", "heldout_auc": round(auc_fit, 4)}]
                 ).to_csv(results_dir / "dsr_fit_eval_v6.csv", index=False)


if __name__ == "__main__":
    main()
