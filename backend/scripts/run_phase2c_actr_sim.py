#!/usr/bin/env python
"""
Phase 2c (v6) — THIRD independent-simulator robustness point (E6).

Re-runs the scheduling panel against an ACT-R declarative-memory learner (a third
generative family, distinct from both the continuous S/D memory model AND the BKT
world) and re-checks the prediction↔scheduling anti-correlation.  This turns the
central finding from a 2-point into a 3-point robustness claim: the anti-
correlation holds under three structurally different physics of memory.

Prediction AUCs are read from phase1_gate_panel_v6.csv (real data, unchanged);
only the scheduling (simulation) side is recomputed, now against ACT-R.

Output: results/phase2c_actr_sim_v6.csv, results/phase2c_correlation_v6.csv
Usage:  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_phase2c_actr_sim.py
"""

from __future__ import annotations

import logging, sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, wilcoxon

from src.memory.memory_model import MemoryModel, MemoryParams
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.karl import KARLScheduler
from src.baselines.fsrs import FSRSScheduler
from src.baselines.leitner import LeitnerScheduler
from src.baselines.dkt import DKTScheduler, DKTModel as _DKTModel
from src.baselines.dkvmn import DKVMNScheduler, DKVMN as _DKVMN
from src.baselines.sakt import SAKTScheduler
from src.baselines.akt import AKTScheduler
from src.baselines.gmt_srs import GMTScheduler
from src.reinforcement_learning.actr_learner import ACTRLearner, ACTRParams
from scripts._sim_common import SPACING_K, SPACING_PENALTY, load_artifacts, run_sim

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()
cpu = torch.device("cpu")
GMT_LAMBDA = 0.05
N_PERM = 200_000


def _rho_from_ranks(r1, r2):
    r1 = r1 - r1.mean(); r2 = r2 - r2.mean()
    d = np.sqrt((r1**2).sum() * (r2**2).sum())
    return float((r1*r2).sum()/d) if d > 0 else 0.0


def main():
    results_dir = _BACKEND / "results"
    df, concept_stats, all_labels, emb, l2i, load_est = load_artifacts()

    # trained deep models (same checkpoints as the gate / Phase 2b)
    dkvmn = _DKVMN(num_c=101, dim_s=50, size_m=20, dropout=0.2, emb_type="qid")
    dkvmn.load_state_dict(torch.load(results_dir/"dkvmn_sim.pt", map_location=cpu, weights_only=True)); dkvmn.eval()
    dkt = _DKTModel(n_concepts=101, hidden_dim=128, dropout=0.2)
    dkt.load_state_dict(torch.load(results_dir/"dkt_sim.pt", map_location=cpu, weights_only=True)); dkt.eval()
    from pykt.models.sakt import SAKT; from pykt.models.akt import AKT
    sakt = SAKT(num_c=101, seq_len=200, emb_size=64, num_attn_heads=8, dropout=0.2, emb_type="qid")
    sakt.load_state_dict(torch.load(results_dir/"sakt_sim.pt", map_location=cpu, weights_only=True)); sakt.eval()
    akt = AKT(n_question=101, n_pid=0, d_model=64, n_blocks=2, dropout=0.2, num_attn_heads=8, kq_same=1, emb_type="qid")
    akt.load_state_dict(torch.load(results_dir/"akt_sim.pt", map_location=cpu, weights_only=True)); akt.eval()

    def make(name):
        if name == "SM-2":     return SM2Scheduler.from_concept_stats(concept_stats)
        if name == "FSRS":     return FSRSScheduler.from_concept_stats(concept_stats)
        if name == "Leitner":  return LeitnerScheduler()
        if name == "HLR":      return HLRScheduler.fit(df)
        if name == "KARL":     return KARLScheduler.build(df)
        if name == "DKVMN":    return DKVMNScheduler(dkvmn, l2i, device=cpu)
        if name == "DKT/DRL-SRS": return DKTScheduler(dkt, l2i, device=cpu)
        if name == "SAKT":     return SAKTScheduler(sakt, l2i, device=cpu)
        if name == "AKT":      return AKTScheduler(akt, l2i, device=cpu)
        if name == "GMT-SRS":
            mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=GMT_LAMBDA))
            return GMTScheduler(mm, emb, l2i, transfer_lambda=GMT_LAMBDA,
                                spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY)

    panel = ["SM-2", "HLR", "KARL", "DKT/DRL-SRS", "DKVMN", "GMT-SRS", "FSRS", "SAKT", "AKT", "Leitner"]
    medians = {l: cs.median_rt_ms for l, cs in concept_stats.items()}

    # ACT-R world (independent family), transfer attached so GMT's transfer is testable
    learner = ACTRLearner(all_labels, ACTRParams(), concept_median_rt_ms=medians)
    learner.attach_transfer_graph(emb, l2i)

    log.info("── Scheduling against ACT-R learner (independent family) ──")
    retention, per_ep, correct_rate = {}, {}, {}
    for seed, name in enumerate(panel, start=1):
        sched = make(name)
        r, ep = run_sim(sched, learner, load_est, all_labels, sched_seed=seed)
        retention[name] = r["avg_final_retention"]; per_ep[name] = np.array(ep)
        correct_rate[name] = r["avg_correct_rate"]
        log.info("  %-14s ACTR-retention=%.4f  (in-session correct=%.3f)",
                 name, r["avg_final_retention"], r["avg_correct_rate"])

    # GMT-SRS vs baselines (paired Wilcoxon)
    gmt = per_ep["GMT-SRS"]; wins = []
    for name in panel:
        if name == "GMT-SRS": continue
        diff = gmt - per_ep[name]
        p = 1.0 if np.allclose(diff, 0) else wilcoxon(gmt, per_ep[name], alternative="greater").pvalue
        wins.append({"vs": name, "gmt": round(float(gmt.mean()),4), "other": round(float(per_ep[name].mean()),4),
                     "median_delta": round(float(np.median(diff)),4), "p_greater": f"{p:.2e}"})

    # anti-correlation: pair unchanged real-data AUC with ACT-R retention
    gate = pd.read_csv(results_dir/"phase1_gate_panel_v6.csv").set_index("Method")
    rows = [{"Method": n, "Pred_AUC": float(gate.loc[n,"Pred_AUC"]),
             "ACTR_Sched_Retention": round(retention[n],4)} for n in panel]
    pdf = pd.DataFrame(rows).sort_values("Pred_AUC", ascending=False)
    pdf.to_csv(results_dir/"phase2c_actr_sim_v6.csv", index=False)

    a, s = pdf["Pred_AUC"].to_numpy(), pdf["ACTR_Sched_Retention"].to_numpy()
    rho, p_an = spearmanr(a, s)
    ar, sr = pd.Series(a).rank().to_numpy(), pd.Series(s).rank().to_numpy()
    rng = np.random.default_rng(42)
    null = np.array([_rho_from_ranks(ar, sr[rng.permutation(len(ar))]) for _ in range(N_PERM)])
    p_perm = float(np.mean(np.abs(null) >= abs(rho)-1e-12))
    pd.DataFrame([{"n": len(a), "spearman_rho": round(float(rho),4), "p_analytic": round(float(p_an),4),
                   "p_permutation": round(p_perm,5), "simulator": "ACT-R (independent family)"}]
                 ).to_csv(results_dir/"phase2c_correlation_v6.csv", index=False)

    order = pdf.sort_values("ACTR_Sched_Retention", ascending=False).Method.tolist()
    print("\n" + "="*66)
    print("PHASE 2c — THIRD independent simulator (ACT-R) robustness point (E6)")
    print("="*66)
    print(pdf.to_string(index=False))
    print("\nGMT-SRS vs baselines under ACT-R (paired Wilcoxon, one-sided greater):")
    print(pd.DataFrame(wins).to_string(index=False))
    print(f"\n  Scheduling order (best→worst retention): {order}")
    print(f"  GMT-SRS ACT-R-retention rank: {order.index('GMT-SRS')+1} / {len(panel)}")
    print(f"  Anti-correlation under ACT-R: rho={rho:+.4f}  perm p={p_perm:.5f}")
    print("="*66)


if __name__ == "__main__":
    main()
