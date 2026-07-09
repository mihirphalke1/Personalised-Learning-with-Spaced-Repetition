#!/usr/bin/env python
"""
v5 robustness grid: does GMT-SRS still win when its belief model is WRONG?

The v3/v4 simulation gave the GMT-SRS scheduler a perfect model of the
learner: identical forgetting curve, identical transfer strength (λ=0.3), and
identical GAT embeddings.  This grid breaks that symmetry.  The scheduler's
belief is FIXED at the published system (λ=0.3, GAT embeddings, spacing K=3);
the learner's true physics varies across cells:

  Learner-λ cells      λ_true ∈ {0.0, 0.1, 0.3, 0.6}   (GAT embeddings)
  Embedding cells      λ_true=0.3, learner embeddings perturbed:
                         noise σ=0.5, noise σ=1.0, fully random
  Asymmetry cell       λ_true=0.3, GAT sims × random asymmetric direction
                         weights U(0.2, 1.0)  (W[i,j] ≠ W[j,i])
  Accuracy-model cell  λ_true=0.3, GAT, steep accuracy curve:
                         P(correct|R) = σ(−1.0 + 3.0·R)  (0.27 → 0.88)

Schedulers per cell (belief never changes):
  Proposed (GMT-SRS)      λ=0.3, GAT, spacing
  GMT no-transfer         λ=0,        spacing      (unconfounded: spacing kept)
  GMT random-attention    λ=0.3, random, spacing
  SM-2                    argmin-R baseline (strongest v4 competitor)

Episode seeds follow the v4 protocol, so all comparisons are paired.

Outputs
-------
  results/robustness_grid_v5.csv                aggregate (cell × scheduler)
  results/per_episode_robustness_v5.csv         per-episode retention
  results/final/tables/robustness_significance_v5.csv
      paired Wilcoxon per cell: GMT vs SM-2 / no-transfer / random-attention

Usage (from backend/ with venv active):
    python scripts/run_robustness_grid.py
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

from src.baselines.sm2 import SM2Scheduler
from scripts._sim_common import (
    SPACING_K, SPACING_PENALTY,
    load_artifacts, make_learner, fresh_gmt, run_sim,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

NOISE_SEED     = 4242
DIRECTION_SEED = 5252


def _perturbed(embeddings: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Mix row-normalised GAT embeddings with Gaussian noise of relative scale sigma."""
    rng   = np.random.default_rng(seed)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    base  = embeddings / (norms + 1e-9)
    noise = rng.standard_normal(embeddings.shape).astype(np.float32)
    noise /= (np.linalg.norm(noise, axis=1, keepdims=True) + 1e-9)
    mixed = base + sigma * noise
    return (mixed / (np.linalg.norm(mixed, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


def _random_emb(shape: tuple, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal(shape).astype(np.float32)
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)


def main() -> None:
    results_dir = _BACKEND / "results"

    log.info("Loading artefacts …")
    df, concept_stats, all_labels, embeddings, label_to_idx, load_est = load_artifacts()
    n = embeddings.shape[0]

    rng_dir = np.random.default_rng(DIRECTION_SEED)
    direction_weights = rng_dir.uniform(0.2, 1.0, size=(n, n)).astype(np.float32)
    np.fill_diagonal(direction_weights, 0.0)

    # (cell_name, learner_kwargs, accuracy_override)
    CELLS = [
        ("learner λ=0.0 (no transfer)",
         dict(learner_lambda=0.0, embeddings=None, label_to_idx=None), None),
        ("learner λ=0.1",
         dict(learner_lambda=0.1, embeddings=embeddings, label_to_idx=label_to_idx), None),
        ("learner λ=0.3 (exact match, v4)",
         dict(learner_lambda=0.3, embeddings=embeddings, label_to_idx=label_to_idx), None),
        ("learner λ=0.6",
         dict(learner_lambda=0.6, embeddings=embeddings, label_to_idx=label_to_idx), None),
        ("perturbed emb σ=0.5 (λ=0.3)",
         dict(learner_lambda=0.3, embeddings=_perturbed(embeddings, 0.5, NOISE_SEED),
              label_to_idx=label_to_idx), None),
        ("perturbed emb σ=1.0 (λ=0.3)",
         dict(learner_lambda=0.3, embeddings=_perturbed(embeddings, 1.0, NOISE_SEED + 1),
              label_to_idx=label_to_idx), None),
        ("random emb (λ=0.3)",
         dict(learner_lambda=0.3, embeddings=_random_emb(embeddings.shape, NOISE_SEED + 2),
              label_to_idx=label_to_idx), None),
        ("asymmetric transfer (λ=0.3, GAT)",
         dict(learner_lambda=0.3, embeddings=embeddings, label_to_idx=label_to_idx,
              direction_weights=direction_weights), None),
        ("steep accuracy P=σ(−1+3R) (λ=0.3, GAT)",
         dict(learner_lambda=0.3, embeddings=embeddings, label_to_idx=label_to_idx),
         dict(p_intercept=-1.0, p_r_weight=3.0)),
    ]

    SCHEDULERS = [
        # (name, factory, sched_seed)
        ("Proposed (GMT-SRS)",
         lambda: fresh_gmt(concept_stats, embeddings, label_to_idx,
                           transfer_lambda=0.3, spacing_k=SPACING_K,
                           spacing_penalty=SPACING_PENALTY), 6),
        ("GMT no-transfer (λ=0, spacing)",
         lambda: fresh_gmt(concept_stats, embeddings, label_to_idx,
                           transfer_lambda=0.0, spacing_k=SPACING_K,
                           spacing_penalty=SPACING_PENALTY), 8),
        ("GMT random-attention (λ=0.3, spacing)",
         lambda: fresh_gmt(concept_stats, embeddings, label_to_idx,
                           transfer_lambda=0.3, random_attention=True,
                           spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY), 9),
        ("SM-2",
         lambda: SM2Scheduler.from_concept_stats(concept_stats), 1),
    ]

    COMPARISONS = [
        ("GMT vs SM-2",             "Proposed (GMT-SRS)", "SM-2"),
        ("GMT vs no-transfer",      "Proposed (GMT-SRS)", "GMT no-transfer (λ=0, spacing)"),
        ("GMT vs random-attention", "Proposed (GMT-SRS)", "GMT random-attention (λ=0.3, spacing)"),
    ]

    rows: list[dict] = []
    per_ep_rows: list[dict] = []
    sig_rows: list[dict] = []

    for cell_name, learner_kwargs, acc_override in CELLS:
        log.info("═══ Cell: %s ═══", cell_name)
        learner = make_learner(df, **learner_kwargs)
        if acc_override:
            learner.params.p_intercept = acc_override["p_intercept"]
            learner.params.p_r_weight  = acc_override["p_r_weight"]

        cell_ep: dict[str, np.ndarray] = {}
        for sched_name, factory, seed in SCHEDULERS:
            sched = factory()
            r, ep_ret = run_sim(sched, learner, load_est, all_labels, sched_seed=seed)
            log.info("  %-42s retention=%.4f  reward=%.4f",
                     sched_name, r["avg_final_retention"], r["avg_episode_reward"])
            cell_ep[sched_name] = np.array(ep_ret, dtype=float)
            rows.append({
                "Cell":                cell_name,
                "Scheduler":           sched_name,
                "Avg Final Retention": round(r["avg_final_retention"], 4),
                "Avg Episode Reward":  round(r["avg_episode_reward"],  4),
                "Avg Correct Rate":    round(r["avg_correct_rate"],    4),
            })
            for ep_idx, ret in enumerate(ep_ret):
                per_ep_rows.append({"cell": cell_name, "scheduler": sched_name,
                                    "episode": ep_idx, "final_retention": ret})

        for comp_name, a, b in COMPARISONS:
            diff = cell_ep[a] - cell_ep[b]
            if np.allclose(diff, 0.0):
                stat, p = float("nan"), 1.0
            else:
                stat, p = wilcoxon(cell_ep[a], cell_ep[b], alternative="greater")
            med = float(np.median(diff))
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "ns")
            log.info("    %-26s p=%.4e  median diff=%+.4f  %s",
                     comp_name, p, med, sig)
            sig_rows.append({"cell": cell_name, "comparison": comp_name,
                             "statistic": stat, "p_value": p,
                             "median_diff": med, "significance": sig})

    grid_df = pd.DataFrame(rows)
    out = results_dir / "robustness_grid_v5.csv"
    grid_df.to_csv(out, index=False)
    log.info("Saved → %s", out)
    print("\nRobustness Grid v5")
    print(grid_df.to_string(index=False))

    pd.DataFrame(per_ep_rows).to_csv(
        results_dir / "per_episode_robustness_v5.csv", index=False)

    out_dir = results_dir / "final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(out_dir / "robustness_significance_v5.csv", index=False)
    print("\nPaired Wilcoxon per cell")
    print(sig_df.to_string(index=False))


if __name__ == "__main__":
    main()
