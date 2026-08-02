#!/usr/bin/env python
"""
v5 — flagship simulation (Table 2) with the learner calibrated to the
EMPIRICALLY FITTED transfer strength instead of the assumed λ=0.3.

The held-out λ-sweep (lambda_sweep_v5.csv) found the transfer strength that
best predicts real ASSISTments outcomes is λ ≈ 0.05, ~6× smaller than the
λ=0.3 used to generate the v4 flagship Table 2.  This script regenerates the
full 6-method simulation with the SimulatedLearner's true physics set to
LEARNER_LAMBDA (default 0.05), so the headline scheduling result is consistent
with what real data supports rather than a transfer-rich world of our own
assumption.

The GMT-SRS scheduler's *belief* λ is a design hyperparameter, evaluated at
two settings for transparency:
  - belief λ = LEARNER_LAMBDA  (matched to the calibrated world)
  - belief λ = 0.3             (the published value)

Everything else — episode protocol, seeds, spacing K=3 — is identical to
run_evaluation_v4.py, so results are paired with v4 and with the v5 grid.

Outputs
-------
  results/simulation_fitted_lambda_v5.csv
  results/per_episode_fitted_lambda_v5.csv
  results/final/tables/simulation_fitted_lambda_significance_v5.csv

Usage (from backend/ with venv active):
    python scripts/run_table2_fitted_lambda.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.karl import KARLScheduler
from src.baselines.dkt import DKTScheduler, DKTModel as _DKTModel
from src.baselines.dkvmn import DKVMNScheduler, DKVMN as _DKVMN
from scripts._sim_common import (
    SPACING_K, SPACING_PENALTY,
    load_artifacts, make_learner, fresh_gmt, run_sim,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

LEARNER_LAMBDA = 0.05   # fitted value (argmax held-out AUC)
cpu = torch.device("cpu")


def main() -> None:
    results_dir = _BACKEND / "results"

    log.info("Loading artefacts …")
    df, concept_stats, all_labels, embeddings, label_to_idx, load_est = load_artifacts()

    log.info("Building learner with FITTED physics (λ=%.2f) …", LEARNER_LAMBDA)
    learner = make_learner(df, learner_lambda=LEARNER_LAMBDA,
                           embeddings=embeddings, label_to_idx=label_to_idx)

    # Baselines (same construction as run_evaluation_v4) ----------------------
    students = np.sort(df["student_id"].unique())
    n_train  = max(1, int(len(students) * 0.8))
    train_df = df[df["student_id"].isin(set(students[:n_train]))].copy()

    log.info("Building baselines …")
    sm2 = SM2Scheduler.from_concept_stats(concept_stats)
    hlr = HLRScheduler.fit(train_df)

    dkvmn_model = _DKVMN(num_c=101, dim_s=50, size_m=20, dropout=0.2,
                         emb_type="qid").to(cpu)
    dkvmn_model.load_state_dict(torch.load(_BACKEND / "results/dkvmn_sim.pt",
                                           map_location=cpu, weights_only=True))
    dkvmn_model.eval()
    dkvmn_sched = DKVMNScheduler(dkvmn_model, label_to_idx, device=cpu)

    dkt_model = _DKTModel(n_concepts=101, hidden_dim=128, dropout=0.2).to(cpu)
    dkt_model.load_state_dict(torch.load(_BACKEND / "results/dkt_sim.pt",
                                         map_location=cpu, weights_only=True))
    dkt_model.eval()
    dkt_sched = DKTScheduler(dkt_model, label_to_idx, device=cpu)

    karl = KARLScheduler.build(df)

    gmt_matched = fresh_gmt(concept_stats, embeddings, label_to_idx,
                            transfer_lambda=LEARNER_LAMBDA,
                            spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY)
    gmt_belief03 = fresh_gmt(concept_stats, embeddings, label_to_idx,
                             transfer_lambda=0.3,
                             spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY)

    methods = [
        ("SM-2",                         "Classical",      sm2,          1),
        ("HLR",                          "Classical",      hlr,          2),
        ("DKVMN",                        "Deep",           dkvmn_sched,  3),
        ("DKT/DRL-SRS",                  "Deep",           dkt_sched,    4),
        ("KARL",                         "Deep/Retrieval", karl,         5),
        (f"Proposed GMT-SRS (belief λ={LEARNER_LAMBDA})", "Proposed", gmt_matched, 6),
        ("Proposed GMT-SRS (belief λ=0.3)",               "Proposed", gmt_belief03, 10),
    ]

    rows: list[dict] = []
    per_ep: dict[str, np.ndarray] = {}
    per_ep_rows: list[dict] = []
    for name, group, sched, seed in methods:
        log.info("  %s …", name)
        r, ep_ret = run_sim(sched, learner, load_est, all_labels, sched_seed=seed)
        log.info("    retention=%.4f  reward=%.4f  correct=%.4f",
                 r["avg_final_retention"], r["avg_episode_reward"],
                 r["avg_correct_rate"])
        per_ep[name] = np.array(ep_ret, dtype=float)
        rows.append({"Method": name, "Group": group,
                     "Avg Final Retention": round(r["avg_final_retention"], 4),
                     "Avg Correct Rate":    round(r["avg_correct_rate"], 4),
                     "Avg Episode Reward":  round(r["avg_episode_reward"], 4)})
        for ep_idx, ret in enumerate(ep_ret):
            per_ep_rows.append({"method": name, "episode": ep_idx,
                                "final_retention": ret})

    sim_df = (pd.DataFrame(rows)
              .sort_values("Avg Final Retention", ascending=False)
              .reset_index(drop=True))
    out = results_dir / "simulation_fitted_lambda_v5.csv"
    sim_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print(f"\nTable 2 (fitted) — learner λ={LEARNER_LAMBDA}")
    print(sim_df.to_string(index=False))

    pd.DataFrame(per_ep_rows).to_csv(
        results_dir / "per_episode_fitted_lambda_v5.csv", index=False)

    # Paired Wilcoxon: matched GMT-SRS vs every baseline ----------------------
    gmt_key = f"Proposed GMT-SRS (belief λ={LEARNER_LAMBDA})"
    gmt = per_ep[gmt_key]
    sig_rows: list[dict] = []
    print(f"\nPaired Wilcoxon: {gmt_key} vs baselines")
    print(f"{'Comparison':<40}{'p-value':>13}{'median Δ':>12}")
    print("-" * 66)
    for name in ["SM-2", "HLR", "KARL", "DKT/DRL-SRS", "DKVMN",
                 "Proposed GMT-SRS (belief λ=0.3)"]:
        diff = gmt - per_ep[name]
        if np.allclose(diff, 0.0):
            stat, p = float("nan"), 1.0
        else:
            stat, p = wilcoxon(gmt, per_ep[name], alternative="greater")
        med = float(np.median(diff))
        sig = ("***" if p < 0.001 else "**" if p < 0.01
               else "*" if p < 0.05 else "ns")
        print(f"{'GMT-SRS vs ' + name:<40}{p:>13.4e}{med:>+12.4f}  {sig}")
        sig_rows.append({"comparison": f"GMT-SRS vs {name}", "statistic": stat,
                         "p_value": p, "median_diff": med})

    out_dir = results_dir / "final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    spath = out_dir / "simulation_fitted_lambda_significance_v5.csv"
    pd.DataFrame(sig_rows).to_csv(spath, index=False)
    print(f"\nSaved → {spath}")


if __name__ == "__main__":
    main()
