#!/usr/bin/env python
"""
Generate five publication-ready figures and save them to results/figures/.

Figures
-------
  1. main_results.png          Two-panel bar chart: harness AUC-ROC (left) and
                                simulation final retention (right), all six methods.
  2. retention_curves.png      Per-step mean retrievability over 40 episode steps
                                for proposed system, best baseline (SM-2), and
                                memory-only greedy. ±1 SE bands.
  3. ablation.png              Horizontal bar chart: final retention for the three
                                component-ablation variants.
  4. forgetting_rate_vs_auc.png  Scatter: forgetting rate (x) vs AUC-ROC (y).
  5. reward_comparison.png     Training curves: episode reward vs timestep for
                                PPO v1 (original reward) and PPO v2 (shaped reward).

Expensive data (per-step retention curves, training reward curves) is cached
to results/figures_cache.json on first run so that subsequent calls are fast.

Usage (from backend/ with venv active):
    python scripts/generate_figures.py
    python scripts/generate_figures.py --no-cache   # force-recompute everything
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import src.reinforcement_learning.environment as _env_mod
from src.reinforcement_learning.environment import SRSEnv, Action, make_env
from src.reinforcement_learning.simulated_learner import SimulatedLearner
from src.cognitive_load.estimator import CognitiveLoadEstimator
from src.baselines.sm2 import SM2Scheduler
from src.memory.memory_model import MemoryModel


# ─────────────────────────────────────────────────────────────────────────────
# Visual identity
# ─────────────────────────────────────────────────────────────────────────────

C_PROPOSED  = "#1D4ED8"   # blue   — proposed system
C_CLASSICAL = "#059669"   # green  — SM-2, HLR
C_DEEP      = "#D97706"   # amber  — DKVMN, DKT/DRL-SRS, KARL

# Ablation variants
C_MEM_ONLY  = C_CLASSICAL
C_MEM_RL    = C_DEEP
C_FULL      = C_PROPOSED

# Training curves
C_V1        = "#9CA3AF"   # gray   — original reward
C_V2        = C_PROPOSED  # blue   — shaped reward

GROUP_COLOR = {
    "Classical":      C_CLASSICAL,
    "Deep":           C_DEEP,
    "Deep/Retrieval": C_DEEP,
    "Proposed":       C_PROPOSED,
}

FIG_DIR  = _BACKEND / "results" / "figures"
CACHE_F  = _BACKEND / "results" / "figures_cache.json"

_T0      = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
N_EP     = 100
MAX_STEPS = 40
WARMUP_N  = 8
SEED_BASE = 20_000


# ─────────────────────────────────────────────────────────────────────────────
# Style helpers
# ─────────────────────────────────────────────────────────────────────────────

def _setup() -> None:
    plt.rcParams.update({
        "font.family":      "sans-serif",
        "font.size":        9,
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "axes.linewidth":   0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon":   False,
        "legend.fontsize":  8,
        "figure.dpi":       150,
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> None:
    p = FIG_DIR / name
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved → {p}")


# ─────────────────────────────────────────────────────────────────────────────
# Environment factory (shared args)
# ─────────────────────────────────────────────────────────────────────────────

_ENV_KW = dict(
    df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
    graph_path    = str(_BACKEND / "data/processed/concept_graph.pkl"),
    gat_ckpt_path = str(_BACKEND / "results/gat_encoder.pt"),
    learner_path  = str(_BACKEND / "results/simulated_learner.json"),
    load_est_path = str(_BACKEND / "results/cognitive_load_estimator.json"),
    max_steps     = MAX_STEPS,
    warmup_n      = WARMUP_N,
)


def _fresh_env(seed: int = 0) -> SRSEnv:
    return make_env(**_ENV_KW, rng_seed=seed)


# ─────────────────────────────────────────────────────────────────────────────
# Per-step retention curves  (Figure 2)
# ─────────────────────────────────────────────────────────────────────────────

def _curves_srsenv(policy, seed_offset: int) -> np.ndarray:
    """Run N_EP episodes in SRSEnv; return (N_EP, MAX_STEPS) mean-R array."""
    env    = _fresh_env(seed=0)
    model  = None
    vn     = None
    mask   = False

    if policy != "greedy":
        model, vn, mask = policy
        if vn is not None:
            vn.training    = False
            vn.norm_reward = False

    curves = np.zeros((N_EP, MAX_STEPS))
    for ep in range(N_EP):
        obs, _ = env.reset(seed=SEED_BASE + seed_offset + ep)
        for step in range(MAX_STEPS):
            if env._seen:
                rs = [env.learner.retrievability(lbl, env._current_time)
                      for lbl in env._seen]
                curves[ep, step] = float(np.mean(rs))
            if policy == "greedy":
                action = int(Action.REVIEW)
            else:
                obs_in = obs.copy().astype(np.float32)
                if mask:
                    obs_in[:64] = 0.0
                if vn is not None:
                    obs_in = vn.normalize_obs(obs_in)
                action, _ = model.predict(obs_in, deterministic=True)
                action = int(action)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    return curves


def _curves_sm2(seed_offset: int) -> np.ndarray:
    """Run SM-2 scheduler for N_EP episodes; return (N_EP, MAX_STEPS) true mean-R array."""
    import pandas as _pd
    df  = _pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    mm  = MemoryModel.from_interactions(df, fit_history=False)
    sm2 = SM2Scheduler.from_concept_stats(mm._stats)

    import torch as _t
    gat_ckpt   = _t.load(_BACKEND / "results/gat_encoder.pt",
                          map_location="cpu", weights_only=False)
    all_labels = list(gat_ckpt["node_labels"])

    learner  = SimulatedLearner.load(
        _BACKEND / "results/simulated_learner.json", df=df, rng_seed=0
    )
    load_est = CognitiveLoadEstimator.load(
        _BACKEND / "results/cognitive_load_estimator.json"
    )

    curves = np.zeros((N_EP, MAX_STEPS))
    for ep in range(N_EP):
        sid     = (SEED_BASE + seed_offset) * 10_000 + ep
        ep_rng  = np.random.default_rng(SEED_BASE + seed_offset + ep)
        learner.reset(student_id=sid)
        learner.rng = np.random.default_rng(SEED_BASE + seed_offset + ep + 100_000)
        load_est.reset()
        seen: set[str] = set()

        warmup = ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        for i, lbl in enumerate(warmup):
            t = _T0 + timedelta(days=-(WARMUP_N - i))
            resp = learner.respond(lbl, t)
            sm2.update(sid, lbl, resp.correct, resp.rt_ms, t)
            seen.add(lbl)

        current_time = _T0
        for step in range(MAX_STEPS):
            rs_true = [learner.retrievability(l, current_time) for l in seen]
            curves[ep, step] = float(np.mean(rs_true))

            rs_sched = {l: sm2.retrievability(sid, l, current_time) for l in seen}
            concept  = min(rs_sched, key=rs_sched.get)

            resp = learner.respond(concept, current_time)
            _ = load_est.observe(concept, resp.rt_ms, resp.correct)
            sm2.update(sid, concept, resp.correct, resp.rt_ms, current_time)
            current_time += timedelta(days=1)
    return curves


# ─────────────────────────────────────────────────────────────────────────────
# Training curves  (Figure 5)
# ─────────────────────────────────────────────────────────────────────────────

class _EvalRewardCallback(BaseCallback):
    """Evaluates the agent every eval_freq steps on a raw (unnormalised) env."""

    def __init__(self, eval_env: SRSEnv, eval_freq: int = 10_000, n_eval: int = 10):
        super().__init__()
        self._env      = eval_env
        self._freq     = eval_freq
        self._n        = n_eval
        self._last     = 0
        self.curve: list[tuple[int, float]] = []

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self._freq:
            self._last = self.num_timesteps
            rewards = []
            for ep in range(self._n):
                obs, _ = self._env.reset(seed=80_000 + ep)
                ep_r = 0.0
                for _ in range(self._env.max_steps):
                    obs_in = obs.copy().astype(np.float32)
                    # Normalise if VecNormalize wraps the training env
                    if hasattr(self.training_env, "normalize_obs"):
                        obs_in = self.training_env.normalize_obs(obs_in)
                    action, _ = self.model.predict(obs_in, deterministic=True)
                    obs, r, terminated, truncated, _ = self._env.step(int(action))
                    ep_r += r
                    if terminated or truncated:
                        break
                rewards.append(ep_r)
            self.curve.append((self.num_timesteps, float(np.mean(rewards))))
        return True


def _train_with_curve(
    reward_version: str,   # "v1" | "v2"
    seed: int = 42,
) -> list[tuple[int, float]]:
    """Train PPO from scratch, return eval reward curve as [(timestep, reward)]."""
    # Patch / restore environment reward constants
    orig_coef    = _env_mod._TERMINAL_BONUS_COEF
    orig_thresh  = _env_mod._OVER_REVIEW_THRESHOLD
    orig_penalty = _env_mod._OVER_REVIEW_PENALTY

    if reward_version == "v1":
        _env_mod._TERMINAL_BONUS_COEF  = 0.0
        _env_mod._OVER_REVIEW_PENALTY  = 0.0

    try:
        train_env  = DummyVecEnv([lambda: _fresh_env(seed)])
        train_env  = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        eval_env   = _fresh_env(seed + 1)

        model = PPO(
            "MlpPolicy", train_env,
            n_steps=512, batch_size=64, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, learning_rate=3e-4,
            ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=0, seed=seed,
        )
        cb = _EvalRewardCallback(eval_env, eval_freq=10_000, n_eval=10)
        model.learn(total_timesteps=200_000, callback=cb)
    finally:
        _env_mod._TERMINAL_BONUS_COEF  = orig_coef
        _env_mod._OVER_REVIEW_THRESHOLD = orig_thresh
        _env_mod._OVER_REVIEW_PENALTY  = orig_penalty

    return cb.curve


# ─────────────────────────────────────────────────────────────────────────────
# Cache
# ─────────────────────────────────────────────────────────────────────────────

def _load_cache() -> dict:
    if CACHE_F.exists():
        return json.loads(CACHE_F.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_F.write_text(json.dumps(cache, indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — main_results
# ─────────────────────────────────────────────────────────────────────────────

def fig_main_results() -> None:
    """Two-panel grouped bar chart: AUC-ROC (left) and final retention (right)."""
    harness = pd.read_csv(_BACKEND / "results/harness_results.csv")
    sim     = pd.read_csv(_BACKEND / "results/simulation_results.csv")

    # Order: descending AUC from harness table
    order   = harness.sort_values("AUC-ROC", ascending=False)["Method"].tolist()
    colors  = [GROUP_COLOR[harness.loc[harness["Method"] == m, "Group"].iloc[0]]
               for m in order]

    auc_vals = [harness.loc[harness["Method"] == m, "AUC-ROC"].iloc[0] for m in order]
    ret_vals = [sim.loc[sim["Method"] == m, "Avg Final Retention"].iloc[0] for m in order]
    x        = np.arange(len(order))
    short    = [m.replace("Proposed (GAT+Mem+RL)", "Proposed")
                 .replace("DKT/DRL-SRS", "DKT")
                 .replace("Deep/Retrieval", "Deep") for m in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    fig.subplots_adjust(wspace=0.38)

    for ax, vals, ylabel, title, ylim in [
        (ax1, auc_vals, "AUC-ROC",        "(a) R-Prediction Accuracy", (0.50, 0.80)),
        (ax2, ret_vals, "Final Retention", "(b) Simulation Retention",  (0.00, 0.52)),
    ]:
        bars = ax.bar(x, vals, color=colors, width=0.6, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9, pad=6)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.grid(axis="y", linewidth=0.4, color="#E5E7EB", zorder=0)
        # Highlight proposed bar with a thin border
        for bar, label in zip(bars, order):
            if "Proposed" in label:
                bar.set_edgecolor(C_PROPOSED)
                bar.set_linewidth(1.5)

    legend_patches = [
        mpatches.Patch(color=C_PROPOSED,  label="Proposed"),
        mpatches.Patch(color=C_CLASSICAL, label="Classical"),
        mpatches.Patch(color=C_DEEP,      label="Deep"),
    ]
    fig.legend(handles=legend_patches, loc="upper center",
               ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    _save(fig, "main_results.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — retention_curves
# ─────────────────────────────────────────────────────────────────────────────

def fig_retention_curves(cache: dict, force: bool) -> dict:
    """Per-step mean retrievability ± 1 SE for three scheduling variants."""
    key = "retention_curves"
    if key not in cache or force:
        print("  Computing per-step retention curves (300 episodes) …")

        # Load PPO v2
        env_rl = _fresh_env(seed=0)
        model  = PPO.load(
            str(_BACKEND / "results/ppo_srs_v2.zip"),
            env=DummyVecEnv([lambda: env_rl]),
        )
        vn_path = _BACKEND / "results/ppo_srs_v2_vecnorm.pkl"
        vn = None
        if vn_path.exists():
            vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: env_rl]))
            vn.training = False; vn.norm_reward = False

        curves_proposed = _curves_srsenv((model, vn, False), seed_offset=0)
        curves_greedy   = _curves_srsenv("greedy",           seed_offset=100)
        curves_sm2      = _curves_sm2(seed_offset=200)

        cache[key] = {
            "proposed": curves_proposed.tolist(),
            "greedy":   curves_greedy.tolist(),
            "sm2":      curves_sm2.tolist(),
        }

    data = cache[key]
    steps = np.arange(1, MAX_STEPS + 1)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for label, arr, color, ls in [
        ("Proposed (GAT+Mem+RL)", np.array(data["proposed"]), C_PROPOSED,  "-"),
        ("SM-2 (best baseline)",  np.array(data["sm2"]),      C_CLASSICAL, "--"),
        ("Memory-only (greedy)",  np.array(data["greedy"]),   "#6B7280",   ":"),
    ]:
        mu = arr.mean(axis=0)
        se = arr.std(axis=0) / np.sqrt(N_EP)
        ax.plot(steps, mu, color=color, ls=ls, lw=1.6, label=label)
        ax.fill_between(steps, mu - se, mu + se, color=color, alpha=0.15)

    ax.set_xlabel("Episode step (day)", fontsize=9)
    ax.set_ylabel("Mean retrievability across seen concepts", fontsize=9)
    ax.set_title("Retention trajectory over a study session", fontsize=9, pad=6)
    ax.set_xlim(1, MAX_STEPS)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(linewidth=0.4, color="#E5E7EB", zorder=0)
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, "retention_curves.png")
    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — ablation
# ─────────────────────────────────────────────────────────────────────────────

def fig_ablation() -> None:
    """Horizontal bar chart: final retention for three ablation variants."""
    abl = pd.read_csv(_BACKEND / "results/ablation_results.csv")
    labels  = [v.replace(" (no graph, no RL)", "\n(no graph, no RL)")
                .replace(" (no graph)", "\n(no graph)")
                for v in abl["Variant"]]
    retvals = abl["Avg Final Retention"].tolist()
    colors  = [C_MEM_ONLY, C_MEM_RL, C_FULL]

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    y = np.arange(len(labels))
    bars = ax.barh(y, retvals, color=colors, height=0.55, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Avg Final Retention", fontsize=9)
    ax.set_title("Component ablation — scheduling quality", fontsize=9, pad=6)
    ax.set_xlim(0, 0.52)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.grid(axis="x", linewidth=0.4, color="#E5E7EB", zorder=0)

    for bar, val in zip(bars, retvals):
        ax.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8, color="#374151")

    # Annotation arrows showing drops
    ax.annotate("", xy=(retvals[1], y[1]), xytext=(retvals[0], y[0]),
                arrowprops=dict(arrowstyle="-|>", color="#9CA3AF", lw=0.8))
    ax.annotate("", xy=(retvals[2], y[2]), xytext=(retvals[1], y[1]),
                arrowprops=dict(arrowstyle="-|>", color="#9CA3AF", lw=0.8))

    legend_patches = [
        mpatches.Patch(color=C_MEM_ONLY, label="Memory only"),
        mpatches.Patch(color=C_MEM_RL,   label="Memory + RL"),
        mpatches.Patch(color=C_FULL,     label="Full system"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8)
    _save(fig, "ablation.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — forgetting_rate_vs_auc
# ─────────────────────────────────────────────────────────────────────────────

def fig_forgetting_vs_auc() -> None:
    """Scatter: forgetting rate (x) vs AUC-ROC (y), labeled by method."""
    harness = pd.read_csv(_BACKEND / "results/harness_results.csv")

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for _, row in harness.iterrows():
        color = GROUP_COLOR[row["Group"]]
        ax.scatter(row["Forgetting Rate (R<0.5)"], row["AUC-ROC"],
                   color=color, s=72, zorder=4, edgecolors="white", linewidths=0.8)
        short = (row["Method"]
                 .replace("Proposed (GAT+Mem+RL)", "Proposed")
                 .replace("DKT/DRL-SRS", "DKT"))
        # Nudge labels to avoid overlap
        dx, dy = 0.005, 0.005
        if short == "SM-2":      dx, dy = -0.038, 0.007
        if short == "HLR":       dx, dy =  0.005, 0.007
        if short == "DKVMN":     dx, dy =  0.005, 0.007
        if short == "DKT":       dx, dy =  0.005, -0.018
        if short == "KARL":      dx, dy = -0.037, 0.007
        if short == "Proposed":  dx, dy =  0.005, 0.007
        ax.text(row["Forgetting Rate (R<0.5)"] + dx,
                row["AUC-ROC"] + dy,
                short, fontsize=8, color="#374151")

    ax.set_xlabel("Forgetting Rate (fraction of reviews with R < 0.5)", fontsize=9)
    ax.set_ylabel("AUC-ROC (R-prediction)", fontsize=9)
    ax.set_title("Discriminability vs conservatism across methods", fontsize=9, pad=6)
    ax.grid(linewidth=0.4, color="#E5E7EB", zorder=0)

    # Ideal corner annotation
    ax.annotate("← better recall\n   coverage",
                xy=(0.16, 0.78), fontsize=7.5, color="#6B7280", style="italic")

    legend_patches = [
        mpatches.Patch(color=C_PROPOSED,  label="Proposed"),
        mpatches.Patch(color=C_CLASSICAL, label="Classical"),
        mpatches.Patch(color=C_DEEP,      label="Deep"),
    ]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=8)
    _save(fig, "forgetting_rate_vs_auc.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — reward_comparison
# ─────────────────────────────────────────────────────────────────────────────

def _smooth(ys: list[float], w: int = 3) -> np.ndarray:
    """Simple moving average."""
    arr = np.array(ys, dtype=float)
    out = np.convolve(arr, np.ones(w) / w, mode="valid")
    # Pad the start so output length matches input
    pad = np.full(len(arr) - len(out), out[0])
    return np.concatenate([pad, out])


def fig_reward_comparison(cache: dict, force: bool) -> dict:
    """Training reward curves for PPO v1 (original) vs PPO v2 (shaped)."""
    key = "training_curves"
    if key not in cache or force:
        print("  Training PPO v1 from scratch (~115 s) …")
        curve_v1 = _train_with_curve("v1", seed=42)
        print("  Training PPO v2 from scratch (~115 s) …")
        curve_v2 = _train_with_curve("v2", seed=42)
        cache[key] = {"v1": curve_v1, "v2": curve_v2}

    cv1 = cache[key]["v1"]
    cv2 = cache[key]["v2"]
    ts1, rw1 = zip(*cv1) if cv1 else ([0], [0])
    ts2, rw2 = zip(*cv2) if cv2 else ([0], [0])

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.array(ts1) / 1000, _smooth(list(rw1), w=3),
            color=C_V1, lw=1.6, ls="--", label="PPO v1 (original reward)")
    ax.plot(np.array(ts2) / 1000, _smooth(list(rw2), w=3),
            color=C_V2, lw=1.6, ls="-",  label="PPO v2 (shaped reward)")

    ax.set_xlabel("Training timesteps (×10³)", fontsize=9)
    ax.set_ylabel("Mean eval episode reward", fontsize=9)
    ax.set_title("Training stability: original vs shaped reward", fontsize=9, pad=6)
    ax.grid(linewidth=0.4, color="#E5E7EB", zorder=0)
    ax.legend(fontsize=8)
    _save(fig, "reward_comparison.png")
    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="Recompute all cached data")
    args = ap.parse_args()
    force = args.no_cache

    _setup()
    cache = {} if force else _load_cache()

    print("Figure 1 — main_results.png")
    fig_main_results()

    print("Figure 2 — retention_curves.png")
    cache = fig_retention_curves(cache, force)
    _save_cache(cache)

    print("Figure 3 — ablation.png")
    fig_ablation()

    print("Figure 4 — forgetting_rate_vs_auc.png")
    fig_forgetting_vs_auc()

    print("Figure 5 — reward_comparison.png")
    cache = fig_reward_comparison(cache, force)
    _save_cache(cache)

    print("\nAll five figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
