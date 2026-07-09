#!/usr/bin/env python
"""
v5 factorial ablation: deconfound transfer vs spacing in GMT-SRS.

The v4 ablation compared:
    Full (λ=0.3, GAT, spacing)  vs  No transfer (λ=0, no spacing)  vs
    Random attention (λ=0.3, spacing)
which conflates the transfer term and the spacing penalty (the "no transfer"
variant disables both), and the only unconfounded contrast — Full vs Random
attention — was not significant (p = 0.185).

This script runs the complete 2×2 factorial over scheduler belief
(transfer on/off × spacing on/off), plus the random-attention cell in both
spacing conditions, all against the identical v4 learner (GAT transfer,
λ=0.3) and identical episode seeds:

    T+S+   Full GMT-SRS        (λ=0.3, GAT, spacing K=3)
    T+S−   Transfer only       (λ=0.3, GAT, no spacing)
    T−S+   Spacing only        (λ=0,           spacing K=3)
    T−S−   Neither             (λ=0,           no spacing)   ← pure argmax direct gain
    R+S+   Random attention    (λ=0.3, random, spacing K=3)
    R+S−   Random attn, no spc (λ=0.3, random, no spacing)

Paired Wilcoxon tests (one-sided, paired by episode index) isolate:
    transfer main effect  : T+S+ vs T−S+   and   T+S− vs T−S−
    spacing  main effect  : T+S+ vs T+S−   and   T−S+ vs T−S−
    GAT vs random signal  : T+S+ vs R+S+   and   T+S− vs R+S−

Outputs
-------
  results/ablation_factorial_v5.csv          aggregate table
  results/per_episode_ablation_v5.csv        per-episode retention (600 rows)
  results/final/tables/ablation_factorial_significance_v5.csv

Usage (from backend/ with venv active):
    python scripts/run_ablation_factorial.py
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


VARIANTS = [
    # (cell, label, transfer_lambda, random_attention, spacing_k, sched_seed)
    ("T+S+", "Full GMT-SRS (λ=0.3, GAT, spacing)",      0.3, False, SPACING_K, 7),
    ("T+S-", "Transfer only (λ=0.3, GAT, no spacing)",  0.3, False, 0,         11),
    ("T-S+", "Spacing only (λ=0, spacing)",             0.0, False, SPACING_K, 12),
    ("T-S-", "Neither (λ=0, no spacing)",               0.0, False, 0,         13),
    ("R+S+", "Random attention (λ=0.3, spacing)",       0.3, True,  SPACING_K, 9),
    ("R+S-", "Random attention (λ=0.3, no spacing)",    0.3, True,  0,         14),
]

CONTRASTS = [
    ("Transfer effect | spacing on  (T+S+ vs T-S+)", "T+S+", "T-S+"),
    ("Transfer effect | spacing off (T+S- vs T-S-)", "T+S-", "T-S-"),
    ("Spacing effect | transfer on  (T+S+ vs T+S-)", "T+S+", "T+S-"),
    ("Spacing effect | transfer off (T-S+ vs T-S-)", "T-S+", "T-S-"),
    ("GAT vs random | spacing on    (T+S+ vs R+S+)", "T+S+", "R+S+"),
    ("GAT vs random | spacing off   (T+S- vs R+S-)", "T+S-", "R+S-"),
]


def main() -> None:
    results_dir = _BACKEND / "results"

    log.info("Loading artefacts …")
    df, concept_stats, all_labels, embeddings, label_to_idx, load_est = load_artifacts()

    log.info("Building v4 learner (GAT transfer, λ=0.3) …")
    learner = make_learner(df, learner_lambda=0.3,
                           embeddings=embeddings, label_to_idx=label_to_idx)

    rows: list[dict] = []
    per_ep: dict[str, np.ndarray] = {}
    per_ep_rows: list[dict] = []

    for cell, label, lam, rand, spacing_k, seed in VARIANTS:
        log.info("  [%s] %s …", cell, label)
        sched = fresh_gmt(concept_stats, embeddings, label_to_idx,
                          transfer_lambda=lam, random_attention=rand,
                          spacing_k=spacing_k, spacing_penalty=SPACING_PENALTY)
        r, ep_ret = run_sim(sched, learner, load_est, all_labels, sched_seed=seed)
        log.info("    reward=%.4f  retention=%.4f  correct=%.4f",
                 r["avg_episode_reward"], r["avg_final_retention"],
                 r["avg_correct_rate"])
        per_ep[cell] = np.array(ep_ret, dtype=float)
        rows.append({
            "Cell":                cell,
            "Variant":             label,
            "Avg Final Retention": round(r["avg_final_retention"], 4),
            "Avg Episode Reward":  round(r["avg_episode_reward"],  4),
            "Avg Correct Rate":    round(r["avg_correct_rate"],    4),
        })
        for ep_idx, ret in enumerate(ep_ret):
            per_ep_rows.append({"cell": cell, "variant": label,
                                "episode": ep_idx, "final_retention": ret})

    abl_df = pd.DataFrame(rows)
    out = results_dir / "ablation_factorial_v5.csv"
    abl_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print("\nFactorial Ablation v5")
    print(abl_df.to_string(index=False))

    pd.DataFrame(per_ep_rows).to_csv(
        results_dir / "per_episode_ablation_v5.csv", index=False)

    # ── Paired Wilcoxon contrasts ─────────────────────────────────────────────
    sig_rows: list[dict] = []
    print(f"\n{'Contrast':<48}  {'p-value':>12}  {'median diff':>12}")
    print("-" * 80)
    for label, a, b in CONTRASTS:
        diff = per_ep[a] - per_ep[b]
        if np.allclose(diff, 0.0):
            stat, p = float("nan"), 1.0
        else:
            stat, p = wilcoxon(per_ep[a], per_ep[b], alternative="greater")
        med = float(np.median(diff))
        sig = ("***" if p < 0.001 else "**" if p < 0.01
               else "*" if p < 0.05 else "ns")
        print(f"{label:<48}  {p:>12.4e}  {med:>+12.4f}  {sig}")
        sig_rows.append({"contrast": label, "statistic": stat,
                         "p_value": p, "median_diff": med})

    out_dir = results_dir / "final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_path = out_dir / "ablation_factorial_significance_v5.csv"
    pd.DataFrame(sig_rows).to_csv(sig_path, index=False)
    print(f"\nSaved → {sig_path}")


if __name__ == "__main__":
    main()
