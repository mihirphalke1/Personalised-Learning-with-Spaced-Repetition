#!/usr/bin/env python
"""
v5 — simulation GAT-vs-random ablation at the FITTED λ=0.05.

Closes the loop between the simulation ablations (§1/§2, which ran at λ=0.3 and
found GAT-vs-random non-significant) and the real-data test (§5, which found
GAT beats random at λ=0.05).  If the graph signal is real at the calibrated
transfer strength, the simulation ablation should now agree.

Learner true physics: GAT transfer, λ=0.05 (fitted).
Scheduler belief varies (spacing K=3 held ON in all transfer variants, so the
transfer contrast is unconfounded by spacing):

  Full GMT-SRS      λ=0.05, GAT,    spacing
  Random attention  λ=0.05, random, spacing
  No transfer       λ=0,            spacing

Paired one-sided Wilcoxon (by episode index):
  Full vs Random       → is the GAT structure worth more than random?
  Full vs No transfer  → is transfer worth anything?

Outputs
-------
  results/ablation_fitted_lambda_v5.csv
  results/final/tables/ablation_fitted_lambda_significance_v5.csv

Usage (from backend/ with venv active):
    python scripts/run_ablation_fitted_lambda.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from scripts._sim_common import (
    SPACING_K, SPACING_PENALTY,
    load_artifacts, make_learner, fresh_gmt, run_sim,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

LEARNER_LAMBDA = 0.05

VARIANTS = [
    # (label, transfer_lambda, random_attention, spacing_k, seed)
    ("Full GMT-SRS (λ=0.05, GAT, spacing)",    0.05, False, SPACING_K, 7),
    ("Random attention (λ=0.05, spacing)",     0.05, True,  SPACING_K, 9),
    ("No transfer (λ=0, spacing)",             0.0,  False, SPACING_K, 12),
]

CONTRASTS = [
    ("GAT vs random (Full vs Random)",   0, 1),
    ("Transfer vs none (Full vs NoTr)",  0, 2),
]


def main() -> None:
    results_dir = _BACKEND / "results"

    log.info("Loading artefacts …")
    df, concept_stats, all_labels, embeddings, label_to_idx, load_est = load_artifacts()

    log.info("Building learner with FITTED physics (λ=%.2f, GAT) …", LEARNER_LAMBDA)
    learner = make_learner(df, learner_lambda=LEARNER_LAMBDA,
                           embeddings=embeddings, label_to_idx=label_to_idx)

    rows: list[dict] = []
    per_ep: list[np.ndarray] = []
    for label, lam, rand, spacing_k, seed in VARIANTS:
        log.info("  %s …", label)
        sched = fresh_gmt(concept_stats, embeddings, label_to_idx,
                          transfer_lambda=lam, random_attention=rand,
                          spacing_k=spacing_k, spacing_penalty=SPACING_PENALTY)
        r, ep_ret = run_sim(sched, learner, load_est, all_labels, sched_seed=seed)
        log.info("    retention=%.4f  reward=%.4f  correct=%.4f",
                 r["avg_final_retention"], r["avg_episode_reward"],
                 r["avg_correct_rate"])
        per_ep.append(np.array(ep_ret, dtype=float))
        rows.append({"Variant": label,
                     "Avg Final Retention": round(r["avg_final_retention"], 4),
                     "Avg Episode Reward":  round(r["avg_episode_reward"], 4),
                     "Avg Correct Rate":    round(r["avg_correct_rate"], 4)})

    abl_df = pd.DataFrame(rows)
    out = results_dir / "ablation_fitted_lambda_v5.csv"
    abl_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print(f"\nSimulation ablation at fitted learner λ={LEARNER_LAMBDA}")
    print(abl_df.to_string(index=False))

    sig_rows: list[dict] = []
    print(f"\n{'Contrast':<36}{'p-value':>13}{'median Δ':>12}")
    print("-" * 62)
    for label, a, b in CONTRASTS:
        diff = per_ep[a] - per_ep[b]
        if np.allclose(diff, 0.0):
            stat, p = float("nan"), 1.0
        else:
            stat, p = wilcoxon(per_ep[a], per_ep[b], alternative="greater")
        med = float(np.median(diff))
        sig = ("***" if p < 0.001 else "**" if p < 0.01
               else "*" if p < 0.05 else "ns")
        print(f"{label:<36}{p:>13.4e}{med:>+12.4f}  {sig}")
        sig_rows.append({"contrast": label, "statistic": stat,
                         "p_value": p, "median_diff": med})

    out_dir = results_dir / "final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    spath = out_dir / "ablation_fitted_lambda_significance_v5.csv"
    pd.DataFrame(sig_rows).to_csv(spath, index=False)
    print(f"\nSaved → {spath}")

    # Loop-closure check
    gat_vs_rand_p = sig_rows[0]["p_value"]
    print("\nLOOP CLOSURE")
    if gat_vs_rand_p < 0.05:
        print(f"  ✓ Simulation now agrees with real data: GAT > random at λ=0.05 "
              f"(p={gat_vs_rand_p:.4f}).")
    else:
        print(f"  ✗ Simulation GAT-vs-random still ns at λ=0.05 "
              f"(p={gat_vs_rand_p:.4f}); the GAT edge is real-data-only.")


if __name__ == "__main__":
    main()
