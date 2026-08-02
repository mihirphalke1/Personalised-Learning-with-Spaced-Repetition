#!/usr/bin/env python
"""
Phase 1.5 (v6) — time-aware KT control (PAPER_PLAN.md E2b).

The Phase-1 gate showed a strong prediction↔scheduling anti-correlation, but the
decomposition revealed it is carried largely by the deep KT models scheduling
badly — and those models are **time-blind** (their retrievability ignores elapsed
time).  A sharp reviewer will object: "you handicapped the deep models with the
argmin-P proxy."  This control answers that by adding a *time-aware* deep KT
(DKT-Forget), whose recall estimate DOES respond to elapsed time, and re-running
the exact Phase-1 panel.

Two questions:
  1. Does DKT-Forget still show the pattern (strong predictor, weak scheduler)?
     → if yes, time-blindness (not the proxy) is refuted as the *sole* cause and
       the anti-correlation is robust to giving deep models a time signal.
  2. Where does DKT-Forget sit vs plain DKT on *scheduling*?  → direct read on
     whether a time signal lifts scheduling at all.

Protocol is identical to run_phase1_gate.py (held-out harness AUC; SimulatedLearner
retention at λ=0.05, sched_seed=11).  The other 10 methods are deterministic under
that protocol, so their numbers are read from phase1_gate_panel_v6.csv and the
11-method ρ / permutation p are recomputed.

Outputs
-------
  results/dkt_forget_sim.pt                    checkpoint (+ gap vocab)
  results/phase1_5_panel_v6.csv                11-method panel
  results/phase1_5_correlation_v6.csv          ρ, p, verdict, DKT-vs-DKT-Forget

Usage:  python scripts/run_phase1_5_timeaware.py [--epochs 20] [--retrain]
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.memory.memory_model import _build_concept_stats
from src.baselines.dkt_forget import train_dkt_forget, DKTForgetScheduler
from pykt.models.dkt_forget import DKTForget
from src.evaluation.harness import EvaluationHarness
from scripts._sim_common import load_artifacts, make_learner, run_sim

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()
cpu = torch.device("cpu")
LEARNER_LAMBDA = 0.05
N_PERM = 200_000
SCHED_SEED = 11   # continues the Phase-1 seeding scheme (SM-2=1 … Leitner=10)


def _rho_from_ranks(r1, r2):
    r1 = r1 - r1.mean(); r2 = r2 - r2.mean()
    d = np.sqrt((r1 ** 2).sum() * (r2 ** 2).sum())
    return float((r1 * r2).sum() / d) if d > 0 else 0.0


def _perm_p(a, s, rho):
    ar = pd.Series(a).rank().to_numpy(); sr = pd.Series(s).rank().to_numpy()
    n = len(ar); rng = np.random.default_rng(42)
    if math.factorial(n) <= N_PERM:
        null = np.array([_rho_from_ranks(ar, sr[list(p)]) for p in itertools.permutations(range(n))])
        kind = "exact"
    else:
        null = np.array([_rho_from_ranks(ar, sr[rng.permutation(n)]) for _ in range(N_PERM)])
        kind = f"MC({N_PERM})"
    return float(np.mean(np.abs(null) >= abs(rho) - 1e-12)), kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()
    results_dir = _BACKEND / "results"

    # ── Data & split (identical to the gate) ─────────────────────────────────
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    students = np.sort(df["student_id"].unique())
    n_train = max(1, int(len(students) * 0.8))
    train_df = df[df["student_id"].isin(set(students[:n_train]))].copy()
    test_df  = df[~df["student_id"].isin(set(students[:n_train]))].copy()
    concept_stats_train = _build_concept_stats(train_df)
    all_labels = sorted(df["concept_label"].unique())
    label_to_idx = {l: i for i, l in enumerate(all_labels)}
    n_concepts = len(all_labels)

    # ── Train / load DKT-Forget ──────────────────────────────────────────────
    ckpt_path = results_dir / "dkt_forget_sim.pt"
    if ckpt_path.exists() and not args.retrain:
        log.info("Loading DKT-Forget checkpoint …")
        ck = torch.load(ckpt_path, map_location=cpu, weights_only=False)
        gap_cfg = ck["gap_cfg"]
        model = DKTForget(num_c=n_concepts, num_rgap=gap_cfg["num_rgap"],
                          num_sgap=gap_cfg["num_sgap"], num_pcount=gap_cfg["num_pcount"],
                          emb_size=64, dropout=0.2, emb_type="qid")
        model.load_state_dict(ck["state"]); model.eval()
    else:
        model, gap_cfg = train_dkt_forget(train_df, label_to_idx, n_concepts=n_concepts,
                                          n_epochs=args.epochs, device=cpu)
        torch.save({"state": model.state_dict(), "gap_cfg": gap_cfg}, ckpt_path)
        log.info("Saved → %s", ckpt_path)

    # ── Task 1 — prediction (held-out harness) ───────────────────────────────
    log.info("Prediction (held-out harness) …")
    sched = DKTForgetScheduler(model, label_to_idx, gap_cfg, device=cpu)
    res = EvaluationHarness(sched, scheduler_name="DKT-Forget").evaluate(test_df, warmup_frac=0.8)
    daf_auc = res.auc_roc
    log.info("  DKT-Forget AUC=%.4f", daf_auc)

    # ── Task 2 — scheduling (simulation) ─────────────────────────────────────
    log.info("Scheduling (simulation, λ=%.2f) …", LEARNER_LAMBDA)
    _, _, sim_labels, sim_emb, sim_l2i, load_est = load_artifacts()
    learner = make_learner(df, learner_lambda=LEARNER_LAMBDA, embeddings=sim_emb, label_to_idx=sim_l2i)
    sched = DKTForgetScheduler(model, label_to_idx, gap_cfg, device=cpu)
    r, _ = run_sim(sched, learner, load_est, sim_labels, sched_seed=SCHED_SEED)
    daf_ret = r["avg_final_retention"]
    log.info("  DKT-Forget retention=%.4f", daf_ret)

    # ── Append to the Phase-1 panel and recompute ────────────────────────────
    panel = pd.read_csv(results_dir / "phase1_gate_panel_v6.csv")
    panel = panel[["Method", "Group", "Pred_AUC", "Sched_Retention"]]
    panel = pd.concat([panel, pd.DataFrame([{
        "Method": "DKT-Forget", "Group": "Deep (time-aware)",
        "Pred_AUC": round(daf_auc, 4), "Sched_Retention": round(daf_ret, 4)}])],
        ignore_index=True)
    panel["Pred_Rank"]  = panel["Pred_AUC"].rank(ascending=False).astype(int)
    panel["Sched_Rank"] = panel["Sched_Retention"].rank(ascending=False).astype(int)
    panel = panel.sort_values("Pred_AUC", ascending=False).reset_index(drop=True)
    panel.to_csv(results_dir / "phase1_5_panel_v6.csv", index=False)
    print("\nPhase-1.5 panel (11 methods)")
    print(panel.to_string(index=False))

    a = panel["Pred_AUC"].to_numpy(); s = panel["Sched_Retention"].to_numpy()
    rho, p_an = spearmanr(a, s)
    p_perm, kind = _perm_p(a, s, rho)

    # DKT vs DKT-Forget head-to-head (the E2b read)
    dkt = panel[panel.Method == "DKT/DRL-SRS"].iloc[0]
    daf = panel[panel.Method == "DKT-Forget"].iloc[0]

    corr = pd.DataFrame([{
        "n_methods": len(panel), "spearman_rho": round(float(rho), 4),
        "p_analytic": round(float(p_an), 4), "p_permutation": round(p_perm, 5),
        "permutation_type": kind,
        "dkt_pred": dkt.Pred_AUC, "dkt_sched": dkt.Sched_Retention,
        "dktforget_pred": daf.Pred_AUC, "dktforget_sched": daf.Sched_Retention,
    }])
    corr.to_csv(results_dir / "phase1_5_correlation_v6.csv", index=False)

    print("\n" + "=" * 64)
    print("PHASE 1.5 — time-aware KT control (E2b)")
    print("=" * 64)
    print(f"  panel size            : {len(panel)} methods")
    print(f"  Spearman ρ            : {rho:+.4f}  (analytic p={p_an:.4f}, perm p={p_perm:.5f} {kind})")
    print(f"  DKT (time-blind)      : pred AUC {dkt.Pred_AUC:.4f} (rank {dkt.Pred_Rank}) | "
          f"sched {dkt.Sched_Retention:.4f} (rank {dkt.Sched_Rank})")
    print(f"  DKT-Forget (time-aware): pred AUC {daf.Pred_AUC:.4f} (rank {daf.Pred_Rank}) | "
          f"sched {daf.Sched_Retention:.4f} (rank {daf.Sched_Rank})")
    lift = daf.Sched_Retention - dkt.Sched_Retention
    print(f"  scheduling lift from time-awareness: {lift:+.4f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
