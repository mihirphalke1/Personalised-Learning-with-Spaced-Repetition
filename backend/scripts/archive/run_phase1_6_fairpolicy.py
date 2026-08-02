#!/usr/bin/env python
"""
Phase 1.6 (v6) — fair scheduling-policy control for the deep predictors.

Phase 1.5 showed the deep KT models schedule badly even when time-aware, which
sharpened (rather than settled) the objection: "the argmin-P proxy is an unfair
scheduler; you handicapped the deep models."  A concrete confound behind that:
GMT-SRS's selection has a spacing penalty, while the deep models' argmin-P
fallback has none.

This control neutralises the spacing confound.  Each deep model is wrapped in
`SpacingPolicyScheduler`, which layers GMT-SRS's *exact* spacing factor over the
model's own recall estimate (priority = (1−R̂)·spacing_factor).  We re-run the
simulation for the 5 deep models under this fair policy, using the same per-method
seeds as the gate (paired), and ask: does spacing rescue their scheduling?

  * If retention stays low → the deep models schedule badly for reasons beyond the
    missing spacing; the anti-correlation is not a spacing artifact.  Critique
    answered.
  * If retention jumps toward the SRS methods → spacing was a real confound;
    reframe the claim.

Outputs
-------
  results/phase1_6_fairpolicy_v6.csv     per-deep-model native vs fair retention
  results/phase1_6_panel_v6.csv          11-method panel using fair deep retention
  results/phase1_6_correlation_v6.csv    ρ / permutation p under the fair policy

Usage:  python scripts/run_phase1_6_fairpolicy.py
"""

from __future__ import annotations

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

from src.baselines.dkt import DKTScheduler, DKTModel as _DKTModel
from src.baselines.dkvmn import DKVMNScheduler, DKVMN as _DKVMN
from src.baselines.sakt import SAKTScheduler
from src.baselines.akt import AKTScheduler
from src.baselines.dkt_forget import DKTForgetScheduler
from src.baselines.spacing_policy import SpacingPolicyScheduler
from scripts._sim_common import SPACING_K, SPACING_PENALTY, load_artifacts, make_learner, run_sim

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()
cpu = torch.device("cpu")
LEARNER_LAMBDA = 0.05
N_PERM = 200_000

# per-method sched_seed, matching the Phase-1 / 1.5 enumeration (paired episodes)
SEEDS = {"DKT/DRL-SRS": 4, "DKVMN": 5, "SAKT": 8, "AKT": 9, "DKT-Forget": 11}


def _rho_from_ranks(r1, r2):
    r1 = r1 - r1.mean(); r2 = r2 - r2.mean()
    d = np.sqrt((r1 ** 2).sum() * (r2 ** 2).sum())
    return float((r1 * r2).sum() / d) if d > 0 else 0.0


def _perm_p(a, s, rho):
    ar = pd.Series(a).rank().to_numpy(); sr = pd.Series(s).rank().to_numpy()
    n = len(ar); rng = np.random.default_rng(42)
    null = np.array([_rho_from_ranks(ar, sr[rng.permutation(n)]) for _ in range(N_PERM)])
    return float(np.mean(np.abs(null) >= abs(rho) - 1e-12))


def main():
    results_dir = _BACKEND / "results"

    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    all_labels = sorted(df["concept_label"].unique())
    label_to_idx = {l: i for i, l in enumerate(all_labels)}
    n_concepts = len(all_labels)

    # ── Load trained deep models ─────────────────────────────────────────────
    dkvmn = _DKVMN(num_c=n_concepts, dim_s=50, size_m=20, dropout=0.2, emb_type="qid")
    dkvmn.load_state_dict(torch.load(results_dir / "dkvmn_sim.pt", map_location=cpu, weights_only=True)); dkvmn.eval()
    dkt = _DKTModel(n_concepts=n_concepts, hidden_dim=128, dropout=0.2)
    dkt.load_state_dict(torch.load(results_dir / "dkt_sim.pt", map_location=cpu, weights_only=True)); dkt.eval()
    from pykt.models.sakt import SAKT
    from pykt.models.akt import AKT
    from pykt.models.dkt_forget import DKTForget
    sakt = SAKT(num_c=n_concepts, seq_len=200, emb_size=64, num_attn_heads=8, dropout=0.2, emb_type="qid")
    sakt.load_state_dict(torch.load(results_dir / "sakt_sim.pt", map_location=cpu, weights_only=True)); sakt.eval()
    akt = AKT(n_question=n_concepts, n_pid=0, d_model=64, n_blocks=2, dropout=0.2, num_attn_heads=8, kq_same=1, emb_type="qid")
    akt.load_state_dict(torch.load(results_dir / "akt_sim.pt", map_location=cpu, weights_only=True)); akt.eval()
    dfck = torch.load(results_dir / "dkt_forget_sim.pt", map_location=cpu, weights_only=False)
    gcfg = dfck["gap_cfg"]
    dktf = DKTForget(num_c=n_concepts, num_rgap=gcfg["num_rgap"], num_sgap=gcfg["num_sgap"],
                     num_pcount=gcfg["num_pcount"], emb_size=64, dropout=0.2, emb_type="qid")
    dktf.load_state_dict(dfck["state"]); dktf.eval()

    def base(name):
        if name == "DKVMN":       return DKVMNScheduler(dkvmn, label_to_idx, device=cpu)
        if name == "DKT/DRL-SRS": return DKTScheduler(dkt, label_to_idx, device=cpu)
        if name == "SAKT":        return SAKTScheduler(sakt, label_to_idx, device=cpu)
        if name == "AKT":         return AKTScheduler(akt, label_to_idx, device=cpu)
        if name == "DKT-Forget":  return DKTForgetScheduler(dktf, label_to_idx, gcfg, device=cpu)

    # ── Re-run sim under the fair spacing policy ─────────────────────────────
    _, _, sim_labels, sim_emb, sim_l2i, load_est = load_artifacts()
    fair_ret = {}
    for name, seed in SEEDS.items():
        learner = make_learner(df, learner_lambda=LEARNER_LAMBDA, embeddings=sim_emb, label_to_idx=sim_l2i)
        sched = SpacingPolicyScheduler(base(name), spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY)
        r, _ = run_sim(sched, learner, load_est, sim_labels, sched_seed=seed)
        fair_ret[name] = r["avg_final_retention"]
        log.info("  %-12s fair-policy retention=%.4f", name, r["avg_final_retention"])

    # ── Compare vs native argmin-P (from phase1_5 panel) ─────────────────────
    panel = pd.read_csv(results_dir / "phase1_5_panel_v6.csv")[["Method", "Group", "Pred_AUC", "Sched_Retention"]]
    native = panel.set_index("Method")["Sched_Retention"].to_dict()
    cmp_rows = [{"Method": n, "native_argminP": round(native[n], 4),
                 "fair_spacing": round(fair_ret[n], 4),
                 "lift": round(fair_ret[n] - native[n], 4)} for n in SEEDS]
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(results_dir / "phase1_6_fairpolicy_v6.csv", index=False)

    # ── Rebuild panel with fair deep retention, recompute ρ ──────────────────
    fair_panel = panel.copy()
    for n, v in fair_ret.items():
        fair_panel.loc[fair_panel.Method == n, "Sched_Retention"] = round(v, 4)
    fair_panel["Pred_Rank"]  = fair_panel["Pred_AUC"].rank(ascending=False).astype(int)
    fair_panel["Sched_Rank"] = fair_panel["Sched_Retention"].rank(ascending=False).astype(int)
    fair_panel = fair_panel.sort_values("Pred_AUC", ascending=False).reset_index(drop=True)
    fair_panel.to_csv(results_dir / "phase1_6_panel_v6.csv", index=False)

    a = fair_panel["Pred_AUC"].to_numpy(); s = fair_panel["Sched_Retention"].to_numpy()
    rho, p_an = spearmanr(a, s)
    p_perm = _perm_p(a, s, rho)
    pd.DataFrame([{"n_methods": len(fair_panel), "spearman_rho": round(float(rho), 4),
                   "p_analytic": round(float(p_an), 4), "p_permutation": round(p_perm, 5),
                   "policy": "fair spacing (deep models)"}]).to_csv(
        results_dir / "phase1_6_correlation_v6.csv", index=False)

    print("\nDeep models: native argmin-P vs fair spacing policy")
    print(cmp.to_string(index=False))
    print("\nPhase-1.6 panel (fair spacing policy for deep models)")
    print(fair_panel.to_string(index=False))
    print("\n" + "=" * 60)
    print("PHASE 1.6 — fair scheduling policy control")
    print("=" * 60)
    print(f"  ρ (fair policy)  : {rho:+.4f}  (analytic p={p_an:.4f}, perm p={p_perm:.5f})")
    print(f"  mean deep lift   : {np.mean([r['lift'] for r in cmp_rows]):+.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
