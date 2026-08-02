#!/usr/bin/env python
"""
Final evaluation: all six baselines + proposed system (GAT + Memory + RL)
+ ablation study isolating the contribution of each component.

Outputs (all written to results/):
  full_comparison.csv            harness metrics for all six methods
  ablation_simulation.csv        simulation metrics for 3 ablation variants
  figures/auc_comparison.png     AUC-ROC bar chart
  figures/retention_curves.png   mean retention over episode steps (ablation)
  figures/efficiency_scatter.png forgetting rate vs AUC scatter
  figures/full_metrics.png       2×2 panel of all four harness metrics

Single-command full reproduction from scratch:
  python scripts/run_baselines.py && \\
  python scripts/run_deep_baselines.py --epochs 20 && \\
  python scripts/train_rl_agent.py && \\
  python scripts/final_evaluation.py

Usage (from backend/ with venv active):
  python scripts/final_evaluation.py
  python scripts/final_evaluation.py --n-episodes 200
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.reinforcement_learning.environment import SRSEnv, Action, make_env
from src.reinforcement_learning.simulated_learner import SimulatedLearner
from src.cognitive_load.estimator import CognitiveLoadEstimator
from src.graph.gat_encoder import GATEncoder

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Final evaluation + ablation")
    p.add_argument("--n-episodes", type=int, default=100,
                   help="Episodes per simulation variant (default 100)")
    p.add_argument("--results-dir", type=Path, default=_BACKEND / "results")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Load prior harness results from JSON files
# ─────────────────────────────────────────────────────────────────────────────

def _load_harness_results(results_dir: Path) -> list[dict]:
    """Collect harness metrics from all three result JSON files."""
    records: list[dict] = []

    # SM-2 and HLR from run_baselines.py
    p = results_dir / "baseline_results.json"
    if p.exists():
        for e in json.loads(p.read_text()):
            records.append({
                "method":          e["scheduler"],
                "auc_roc":         e["auc_roc"],
                "mae":             e["mae"],
                "forgetting_rate": e["forgetting_rate"],
                "avg_r_at_review": e["avg_r_at_review"],
                "n_students":      e["n_students"],
                "n_test":          e["n_test_interactions"],
                "group":           "classical",
            })

    # MemModel from train_rl_agent.py
    p = results_dir / "rl_comparison.json"
    if p.exists():
        for e in json.loads(p.read_text()).get("harness", []):
            name = e.get("scheduler_name", e.get("scheduler", ""))
            if name == "MemModel":
                records.append({
                    "method":          "Proposed (GAT+Mem+RL)",
                    "auc_roc":         e["auc_roc"],
                    "mae":             e["mae"],
                    "forgetting_rate": e["forgetting_rate"],
                    "avg_r_at_review": e["avg_r_at_review"],
                    "n_students":      e["n_students"],
                    "n_test":          e["n_test_interactions"],
                    "group":           "proposed",
                })

    # DKVMN, DKT, KARL from run_deep_baselines.py
    p = results_dir / "deep_baseline_results.json"
    if p.exists():
        for e in json.loads(p.read_text()):
            records.append({
                "method":          e["scheduler"],
                "auc_roc":         e["auc_roc"],
                "mae":             e["mae"],
                "forgetting_rate": e["forgetting_rate"],
                "avg_r_at_review": e["avg_r_at_review"],
                "n_students":      e["n_students"],
                "n_test":          e["n_test_interactions"],
                "group":           "deep",
            })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Simulation with per-step retention tracking
# ─────────────────────────────────────────────────────────────────────────────

class _GreedyPolicy:
    def predict(self, obs, deterministic=True):
        return int(Action.REVIEW)


class _PPOPolicy:
    """PPO agent with optional VecNormalize and optional GAT masking."""

    def __init__(
        self,
        model:     PPO,
        vecnorm:   VecNormalize | None = None,
        mask_gat:  bool = False,
    ) -> None:
        self._model   = model
        self._vn      = vecnorm
        self._mask    = mask_gat

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> int:
        obs_in = obs.copy().astype(np.float32)
        if self._mask:
            obs_in[..., :64] = 0.0   # zero the GAT embedding slice before normalisation
        if self._vn is not None:
            obs_in = self._vn.normalize_obs(obs_in)
        action, _ = self._model.predict(obs_in, deterministic=deterministic)
        return int(action)


def _simulate(
    env:        SRSEnv,
    policy,
    n_episodes: int,
    seed_base:  int = 0,
) -> tuple[np.ndarray, list[dict]]:
    """Run n_episodes and return (step_curves, episode_metrics).

    step_curves : (n_episodes, max_steps) float  — mean R over seen concepts
    episode_metrics : list of per-episode dicts
    """
    max_steps    = env.max_steps
    step_curves  = np.zeros((n_episodes, max_steps), dtype=float)
    ep_metrics   = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        ep_reward = 0.0
        corrects: list[float] = []

        for step in range(max_steps):
            # Record mean R BEFORE the step (so step 0 = warm-up state)
            if env._seen:
                mean_r = float(np.mean([
                    env.learner.retrievability(lbl, env._current_time)
                    for lbl in env._seen
                ]))
            else:
                mean_r = 0.0
            step_curves[ep, step] = mean_r

            action = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            if info["correct"] is not None:
                corrects.append(float(info["correct"]))
            if terminated or truncated:
                # Fill remaining steps with final R
                if env._seen:
                    final_r = float(np.mean([
                        env.learner.retrievability(lbl, env._current_time)
                        for lbl in env._seen
                    ]))
                else:
                    final_r = 0.0
                step_curves[ep, step + 1:] = final_r
                break

        ep_metrics.append({
            "reward":          ep_reward,
            "final_retention": float(step_curves[ep, -1]),
            "correct_rate":    float(np.mean(corrects)) if corrects else 0.0,
        })

    return step_curves, ep_metrics


def _agg_metrics(name: str, ep_metrics: list[dict]) -> dict:
    return {
        "variant":             name,
        "avg_episode_reward":  float(np.mean([m["reward"]          for m in ep_metrics])),
        "avg_final_retention": float(np.mean([m["final_retention"]  for m in ep_metrics])),
        "avg_correct_rate":    float(np.mean([m["correct_rate"]     for m in ep_metrics])),
        "n_episodes":          len(ep_metrics),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

_COLORS = {
    "classical": "#4C72B0",   # blue
    "deep":      "#DD8452",   # orange
    "proposed":  "#55A868",   # green
    "no_gat":    "#C44E52",   # red
    "greedy":    "#8172B2",   # purple
}

_STYLE = dict(dpi=150, bbox_inches="tight")


def _plot_auc_bar(records: list[dict], out_path: Path) -> None:
    """Horizontal bar chart of AUC-ROC for all six harness methods."""
    fig, ax = plt.subplots(figsize=(8, 4.5))

    methods = [r["method"] for r in records]
    aucs    = [r["auc_roc"] for r in records]
    colors  = [_COLORS.get(r["group"], "#888888") for r in records]

    y = np.arange(len(methods))
    bars = ax.barh(y, aucs, color=colors, edgecolor="white", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=10)
    ax.set_xlabel("AUC-ROC", fontsize=11)
    ax.set_title("Retention Prediction Accuracy (AUC-ROC)\nHigher is better", fontsize=11)
    ax.set_xlim(0.5, 0.82)
    ax.axvline(0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    for bar, val in zip(bars, aucs):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)

    patches = [
        mpatches.Patch(color=_COLORS["classical"], label="Classical"),
        mpatches.Patch(color=_COLORS["deep"],      label="Deep / Retrieval"),
        mpatches.Patch(color=_COLORS["proposed"],  label="Proposed (GAT+Mem+RL)"),
    ]
    ax.legend(handles=patches, fontsize=9, loc="lower right")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(out_path, **_STYLE)
    plt.close(fig)
    log.info("Saved %s", out_path)


def _plot_retention_curves(
    curves:     dict[str, np.ndarray],
    out_path:   Path,
) -> None:
    """Mean retention (± 1 SE) over episode steps for each ablation variant."""
    fig, ax = plt.subplots(figsize=(8, 4.5))

    style_map = {
        "Proposed (GAT+Mem+RL)": (_COLORS["proposed"], "-",  "o"),
        "No-GAT (Mem+RL)":       (_COLORS["no_gat"],   "--", "s"),
        "Greedy (REVIEW only)":  (_COLORS["greedy"],   ":",  "^"),
    }

    steps = None
    for name, arr in curves.items():
        mean = arr.mean(axis=0)
        se   = arr.std(axis=0) / np.sqrt(len(arr))
        if steps is None:
            steps = np.arange(len(mean))
        color, ls, marker = style_map.get(name, ("#888888", "-", "."))
        ax.plot(steps, mean, label=name, color=color, linestyle=ls,
                marker=marker, markersize=3, markevery=5, linewidth=1.8)
        ax.fill_between(steps, mean - se, mean + se, alpha=0.15, color=color)

    ax.set_xlabel("Episode Day (step)", fontsize=11)
    ax.set_ylabel("Mean Retrievability R", fontsize=11)
    ax.set_title("Retention Over Episode Time — Ablation Study", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, **_STYLE)
    plt.close(fig)
    log.info("Saved %s", out_path)


def _plot_efficiency_scatter(records: list[dict], out_path: Path) -> None:
    """Scatter: forgetting rate (x) vs AUC-ROC (y).  Lower-left = better on both."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for r in records:
        color  = _COLORS.get(r["group"], "#888888")
        ax.scatter(r["forgetting_rate"], r["auc_roc"],
                   color=color, s=120, zorder=5, edgecolors="white", linewidths=1)
        ax.annotate(r["method"],
                    (r["forgetting_rate"], r["auc_roc"]),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=8.5, color=color)

    ax.set_xlabel("Forgetting Rate  (fraction of reviews with R < 0.5)\nLower is better →",
                  fontsize=10)
    ax.set_ylabel("AUC-ROC   ↑ Higher is better", fontsize=10)
    ax.set_title("Review Efficiency vs Discriminability", fontsize=11)

    patches = [
        mpatches.Patch(color=_COLORS["classical"], label="Classical"),
        mpatches.Patch(color=_COLORS["deep"],      label="Deep / Retrieval"),
        mpatches.Patch(color=_COLORS["proposed"],  label="Proposed"),
    ]
    ax.legend(handles=patches, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, **_STYLE)
    plt.close(fig)
    log.info("Saved %s", out_path)


def _plot_full_metrics(records: list[dict], out_path: Path) -> None:
    """2×2 panel of all four harness metrics."""
    metrics = [
        ("auc_roc",         "AUC-ROC",                    True,  (0.50, 0.82)),
        ("mae",             "MAE (lower = better)",        False, (0.28, 0.40)),
        ("forgetting_rate", "Forgetting Rate (R < 0.5)",   False, (0.10, 0.45)),
        ("avg_r_at_review", "Avg R at Review",             True,  (0.55, 0.90)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.flatten()

    methods = [r["method"] for r in records]
    colors  = [_COLORS.get(r["group"], "#888888") for r in records]
    y       = np.arange(len(methods))

    for ax, (col, label, higher_better, xlim) in zip(axes, metrics):
        vals = [r[col] for r in records]
        bars = ax.barh(y, vals, color=colors, edgecolor="white", height=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(methods, fontsize=8.5)
        ax.set_xlabel(label, fontsize=9)
        ax.set_xlim(*xlim)
        ax.invert_yaxis()
        arrow = "↑" if higher_better else "↓"
        ax.set_title(f"{label}  {arrow} better", fontsize=9)
        for bar, val in zip(bars, vals):
            ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=7.5)
        ax.grid(True, axis="x", alpha=0.3)

    patches = [
        mpatches.Patch(color=_COLORS["classical"], label="Classical"),
        mpatches.Patch(color=_COLORS["deep"],      label="Deep / Retrieval"),
        mpatches.Patch(color=_COLORS["proposed"],  label="Proposed"),
    ]
    fig.legend(handles=patches, fontsize=9, loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Full Harness Comparison — All Metrics", fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, **_STYLE)
    plt.close(fig)
    log.info("Saved %s", out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    results_dir = args.results_dir
    fig_dir     = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load all harness results ───────────────────────────────────────────
    log.info("Loading harness results …")
    records = _load_harness_results(results_dir)
    if not records:
        log.error("No harness result JSON files found. Run the baseline scripts first.")
        sys.exit(1)

    # Display order: classical → deep → proposed
    order = ["SM-2", "HLR", "DKVMN", "DKT/DRL-SRS", "KARL", "Proposed (GAT+Mem+RL)"]
    records = sorted(records, key=lambda r: order.index(r["method"])
                               if r["method"] in order else 99)

    log.info("Harness results loaded for: %s",
             ", ".join(r["method"] for r in records))

    # ── 2. Load PPO checkpoint + VecNormalize ─────────────────────────────────
    ckpt_path   = results_dir / "ppo_srs.zip"
    vecnorm_path = results_dir / "ppo_srs_vecnorm.pkl"

    log.info("Loading PPO checkpoint from %s …", ckpt_path)
    _dummy_env = make_env(
        df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
        graph_path    = str(_BACKEND / "data/processed/concept_graph.pkl"),
        gat_ckpt_path = str(results_dir / "gat_encoder.pt"),
        learner_path  = str(results_dir / "simulated_learner.json"),
        load_est_path = str(results_dir / "cognitive_load_estimator.json"),
        rng_seed      = args.seed,
    )
    ppo_model = PPO.load(ckpt_path, env=DummyVecEnv([lambda: _dummy_env]))

    vecnorm = None
    if vecnorm_path.exists():
        log.info("Loading VecNormalize stats …")
        vecnorm = VecNormalize.load(
            str(vecnorm_path),
            DummyVecEnv([lambda: _dummy_env]),
        )
        vecnorm.training    = False
        vecnorm.norm_reward = False

    def _fresh_env(seed: int = 0) -> SRSEnv:
        return make_env(
            df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
            graph_path    = str(_BACKEND / "data/processed/concept_graph.pkl"),
            gat_ckpt_path = str(results_dir / "gat_encoder.pt"),
            learner_path  = str(results_dir / "simulated_learner.json"),
            load_est_path = str(results_dir / "cognitive_load_estimator.json"),
            rng_seed      = seed,
        )

    # ── 3. Ablation simulation ────────────────────────────────────────────────
    n_ep = args.n_episodes
    log.info("Running ablation simulation (%d episodes each) …", n_ep)

    policies = {
        "Proposed (GAT+Mem+RL)": _PPOPolicy(ppo_model, vecnorm, mask_gat=False),
        "No-GAT (Mem+RL)":       _PPOPolicy(ppo_model, vecnorm, mask_gat=True),
        "Greedy (REVIEW only)":  _GreedyPolicy(),
    }

    sim_curves:  dict[str, np.ndarray] = {}
    sim_metrics: list[dict]            = []
    seed_offsets = {"Proposed (GAT+Mem+RL)": 1000,
                    "No-GAT (Mem+RL)":        2000,
                    "Greedy (REVIEW only)":   3000}

    for name, policy in policies.items():
        log.info("  Running '%s' …", name)
        env = _fresh_env(seed=seed_offsets[name])
        curves, ep_m = _simulate(env, policy, n_ep, seed_base=seed_offsets[name])
        sim_curves[name]  = curves
        sim_metrics.append(_agg_metrics(name, ep_m))
        log.info("    reward=%.3f  final_retention=%.3f  correct_rate=%.3f",
                 sim_metrics[-1]["avg_episode_reward"],
                 sim_metrics[-1]["avg_final_retention"],
                 sim_metrics[-1]["avg_correct_rate"])

    # ── 4. Save CSVs ──────────────────────────────────────────────────────────
    log.info("Saving CSVs …")

    harness_df = pd.DataFrame(records)
    harness_df.to_csv(results_dir / "full_comparison.csv", index=False)
    log.info("  Saved full_comparison.csv")

    sim_df = pd.DataFrame(sim_metrics)
    sim_df.to_csv(results_dir / "ablation_simulation.csv", index=False)
    log.info("  Saved ablation_simulation.csv")

    # ── 5. Print comparison tables ────────────────────────────────────────────
    col_w = 26
    total  = col_w * (1 + len(records))
    print(f"\n{'═'*total}")
    print("  Full Harness Comparison")
    print(f"{'═'*total}")
    hdr = "│".join([f"{'Metric':<{col_w}}"] + [f"{r['method']:<{col_w}}" for r in records])
    print(f"  {hdr}")
    print(f"  {'─'*total}")
    for metric, label in [
        ("auc_roc",         "AUC-ROC"),
        ("mae",             "MAE"),
        ("forgetting_rate", "Forgetting rate (R<0.5)"),
        ("avg_r_at_review", "Avg R at review"),
    ]:
        row = "│".join([f"{label:<{col_w}}"] +
                       [f"{r[metric]:<{col_w}.4f}" for r in records])
        print(f"  {row}")
    print(f"{'═'*total}")

    print(f"\n{'═'*80}")
    print("  Ablation Study — Simulation Metrics")
    print(f"{'═'*80}")
    hdr2 = f"  {'Variant':<28}{'Avg Reward':<16}{'Avg Ret.':<16}{'Correct Rate':<14}"
    print(hdr2)
    print(f"  {'─'*74}")
    for m in sim_metrics:
        print(f"  {m['variant']:<28}{m['avg_episode_reward']:<16.4f}"
              f"{m['avg_final_retention']:<16.4f}{m['avg_correct_rate']:<14.4f}")
    print(f"{'═'*80}\n")

    # ── 6. Generate figures ───────────────────────────────────────────────────
    log.info("Generating figures …")
    _plot_auc_bar(records,         fig_dir / "auc_comparison.png")
    _plot_retention_curves(sim_curves, fig_dir / "retention_curves.png")
    _plot_efficiency_scatter(records,  fig_dir / "efficiency_scatter.png")
    _plot_full_metrics(records,        fig_dir / "full_metrics.png")

    log.info("All outputs written to %s", results_dir)


if __name__ == "__main__":
    main()
