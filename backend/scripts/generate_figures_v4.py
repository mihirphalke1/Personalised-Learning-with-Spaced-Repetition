#!/usr/bin/env python
"""
Generate publication-ready figures for v4 (final) results.

Outputs (all saved to results/final/figures/):
  main_results.png       — retention (simulation) + AUC-ROC (harness) bar charts
  transfer_mechanism.png — two-panel illustration of cross-concept transfer
  ablation.png           — horizontal bar chart: retention + reward for 3 ablation variants
  retention_over_episode.png — already exists (moved from v2); re-generated here for v4

Usage (from backend/ with venv active):
    python scripts/generate_figures_v4.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Consistent color scheme
# ─────────────────────────────────────────────────────────────────────────────

C_PROPOSED  = "#1D4ED8"   # blue
C_CLASSICAL = "#059669"   # green
C_DEEP      = "#D97706"   # amber

GROUP_COLOR = {
    "Proposed":       C_PROPOSED,
    "Classical":      C_CLASSICAL,
    "Deep":           C_DEEP,
    "Deep/Retrieval": "#7C3AED",  # violet for KARL
}

OUT = _BACKEND / "results/final/figures"
OUT.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load tables
# ─────────────────────────────────────────────────────────────────────────────

SIM_DF     = pd.read_csv(_BACKEND / "results/final/tables/simulation_results.csv")
HARNESS_DF = pd.read_csv(_BACKEND / "results/final/tables/harness_results.csv")
ABL_DF     = pd.read_csv(_BACKEND / "results/final/tables/ablation_results.csv")

# Merge group info into harness
_group_map = dict(zip(SIM_DF["Method"], SIM_DF["Group"]))
HARNESS_DF = HARNESS_DF.copy()
HARNESS_DF["Group"] = HARNESS_DF["Method"].map(_group_map)

# Sort simulation by retention (already sorted, but be safe)
SIM_DF = SIM_DF.sort_values("Avg Final Retention", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — main_results.png
# ─────────────────────────────────────────────────────────────────────────────

def fig_main_results():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A — Final Retention (simulation)
    ax = axes[0]
    methods  = SIM_DF["Method"].tolist()
    retentions = SIM_DF["Avg Final Retention"].tolist()
    groups   = SIM_DF["Group"].tolist()
    colors   = [GROUP_COLOR[g] for g in groups]
    bars = ax.barh(methods[::-1], retentions[::-1], color=colors[::-1],
                   edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, retentions[::-1]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Average Final Retention", fontsize=11)
    ax.set_title("(A) Scheduling Quality\n(Simulation, 100 eps × 40 steps)", fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.axvline(0.8547, color=C_PROPOSED, linestyle="--", linewidth=1.2, alpha=0.6)
    ax.grid(axis="x", alpha=0.3)

    # Panel B — AUC-ROC (harness)
    ax = axes[1]
    h_sorted = HARNESS_DF.sort_values("AUC-ROC", ascending=False)
    h_methods  = h_sorted["Method"].tolist()
    h_aucs     = h_sorted["AUC-ROC"].tolist()
    h_groups   = h_sorted["Group"].tolist()
    h_colors   = [GROUP_COLOR.get(g, "gray") for g in h_groups]
    bars = ax.barh(h_methods[::-1], h_aucs[::-1], color=h_colors[::-1],
                   edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, h_aucs[::-1]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlabel("AUC-ROC", fontsize=11)
    ax.set_title("(B) R-Prediction Accuracy\n(Harness, 51,787 test interactions)", fontsize=11)
    ax.set_xlim(0.4, 0.85)
    ax.grid(axis="x", alpha=0.3)

    # Shared legend
    legend_handles = [
        mpatches.Patch(color=C_PROPOSED,  label="Proposed (GMT-SRS)"),
        mpatches.Patch(color=C_CLASSICAL, label="Classical"),
        mpatches.Patch(color=C_DEEP,      label="Deep"),
        mpatches.Patch(color="#7C3AED",   label="Deep/Retrieval"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("GMT-SRS: Graph-Memory Transfer Scheduler — Final Results (v4)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = OUT / "main_results.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — transfer_mechanism.png
# ─────────────────────────────────────────────────────────────────────────────

def fig_transfer_mechanism():
    from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
    import pandas as _pd

    df = _pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = _pd.to_datetime(df["timestamp"], utc=True)
    concept_stats = _build_concept_stats(df)

    ckpt        = torch.load(_BACKEND / "results/gat_encoder.pt",
                             map_location="cpu", weights_only=False)
    embeddings  = ckpt["embeddings"].numpy()
    node_labels = list(ckpt["node_labels"])
    l2i         = {lbl: i for i, lbl in enumerate(node_labels)}

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_n = embeddings / (norms + 1e-9)

    # Find most-similar pair
    sims  = emb_n @ emb_n.T
    np.fill_diagonal(sims, -1)
    i_idx = int(np.unravel_index(sims.argmax(), sims.shape)[0])
    j_idx = int(np.unravel_index(sims.argmax(), sims.shape)[1])
    label_A = node_labels[i_idx]
    label_B = node_labels[j_idx]

    def _sim(mm, la, lb):
        ia, ib = l2i[la], l2i[lb]
        n = mm._emb_norm
        return float(n[ia] @ n[ib])

    T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def _run(use_transfer):
        lam = 0.3 if use_transfer else 0.0
        mm  = MemoryModel(concept_stats, MemoryParams(transfer_lambda=lam))
        mm.attach_transfer_graph(embeddings, l2i)
        t_seed = T0 - timedelta(days=30)
        for lbl in [label_A, label_B]:
            mm.update(0, lbl, correct=1, rt_ms=2000, timestamp=t_seed)
        days, rA, rB = [], [], []
        for d in range(31):
            t = T0 + timedelta(days=d)
            days.append(d)
            rA.append(mm.retrievability(0, label_A, t))
            rB.append(mm.retrievability(0, label_B, t))
            if d % 3 == 0:
                mm.update(0, label_A, correct=1, rt_ms=2000, timestamp=t)
        return days, rA, rB

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, use_tr, title in zip(axes,
                                  [True, False],
                                  ["With Transfer (λ=0.3)", "Without Transfer (λ=0)"]):
        days, rA, rB = _run(use_tr)
        ax.plot(days, rA, color=C_PROPOSED,  linewidth=2.0, label=f"A: {label_A[:30]}")
        ax.plot(days, rB, color=C_CLASSICAL, linewidth=2.0, linestyle="--",
                label=f"B: {label_B[:30]}")
        for d in range(0, 31, 3):
            ax.axvline(d, color="gray", linewidth=0.4, linestyle=":")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Day", fontsize=10)
        ax.set_ylabel("Retrievability R(t)", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)

    cos_val = float(emb_n[i_idx] @ emb_n[j_idx])
    fig.suptitle(f"Cross-Concept Memory Transfer\n"
                 f"Only concept A is reviewed (every 3 days).  "
                 f"cosine(A, B) = {cos_val:.3f}",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = OUT / "transfer_mechanism.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — ablation.png
# ─────────────────────────────────────────────────────────────────────────────

def fig_ablation():
    abl = ABL_DF.copy()
    short = {
        "Full GMT-SRS (λ=0.3, GAT)": "Full GMT-SRS\n(λ=0.3, GAT, spacing)",
        "No transfer (λ=0)":          "No Transfer\n(λ=0)",
        "Random attention (λ=0.3)":   "Random Attention\n(λ=0.3, spacing)",
    }
    abl["Label"] = abl["Variant"].map(short)

    colors = [C_PROPOSED, "#9CA3AF", "#F59E0B"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Panel A — Retention
    ax = axes[0]
    bars = ax.barh(abl["Label"][::-1], abl["Avg Final Retention"][::-1],
                   color=colors[::-1], edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, abl["Avg Final Retention"][::-1].tolist()):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Average Final Retention", fontsize=10)
    ax.set_title("(A) Final Retention", fontsize=11)
    ax.set_xlim(0.7, 1.0)
    ax.grid(axis="x", alpha=0.3)

    # Panel B — Episode Reward
    ax = axes[1]
    bars = ax.barh(abl["Label"][::-1], abl["Avg Episode Reward"][::-1],
                   color=colors[::-1], edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, abl["Avg Episode Reward"][::-1].tolist()):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Average Episode Reward", fontsize=10)
    ax.set_title("(B) Episode Reward", fontsize=11)
    ax.set_xlim(9, 14)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("GMT-SRS Component Ablation (v4)\n"
                 "Learner has GAT transfer (λ=0.3) in all variants; only scheduler belief varies.",
                 fontsize=10, fontweight="bold")
    plt.tight_layout()
    out = OUT / "ablation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — retention_over_episode.png  (re-run per-step curves with v4 sched)
# ─────────────────────────────────────────────────────────────────────────────

def fig_retention_over_episode():
    from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
    from src.baselines.gmt_srs import GMTScheduler
    from src.baselines.sm2 import SM2Scheduler
    from src.baselines.karl import KARLScheduler
    from src.cognitive_load.estimator import CognitiveLoadEstimator
    from src.reinforcement_learning.simulated_learner import SimulatedLearner
    import pandas as _pd

    N_EPISODES = 50   # reduced for speed; enough for ±1 SE bands
    WARMUP_N   = 8
    MAX_STEPS  = 40
    SEED_BASE  = 20_000
    T0         = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
    SPACING_K       = 3
    SPACING_PENALTY = 0.3

    df = _pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = _pd.to_datetime(df["timestamp"], utc=True)
    concept_stats   = _build_concept_stats(df)
    all_labels      = list(concept_stats.keys())

    ckpt        = torch.load(_BACKEND / "results/gat_encoder.pt",
                             map_location="cpu", weights_only=False)
    embeddings  = ckpt["embeddings"].numpy()
    node_labels = list(ckpt["node_labels"])
    l2i         = {lbl: i for i, lbl in enumerate(node_labels)}

    learner  = SimulatedLearner.load(
        str(_BACKEND / "results/simulated_learner.json"), df=df)
    load_est = CognitiveLoadEstimator.load(
        str(_BACKEND / "results/cognitive_load_estimator.json"))
    learner.attach_transfer_graph(embeddings, l2i)

    def _collect_curves(sched_factory, seed_offset):
        per_ep = []
        for ep in range(N_EPISODES):
            student_id = (seed_offset * 10_000 + ep)
            ep_rng     = np.random.default_rng(SEED_BASE + ep)
            learner.reset(student_id=student_id)
            learner.rng = np.random.default_rng(SEED_BASE + ep + 100_000)
            load_est.reset()
            seen: list[str] = []
            sched = sched_factory()

            for i, label in enumerate(
                ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
            ):
                t = T0 + timedelta(days=-(WARMUP_N - i))
                resp = learner.respond(label, t)
                sched.update(student_id, label, resp.correct, resp.rt_ms, t)
                seen.append(label)

            current_time = T0
            step_retentions = []
            has_select = hasattr(sched, "select") and callable(sched.select)

            for step in range(MAX_STEPS):
                if has_select:
                    concept, _ = sched.select(student_id, seen, current_time)
                else:
                    rs      = {l: sched.retrievability(student_id, l, current_time) for l in seen}
                    concept = min(rs, key=rs.get)

                resp = learner.respond(concept, current_time)
                sched.update(student_id, concept, resp.correct, resp.rt_ms, current_time)

                current_time += timedelta(days=1)
                step_r = np.mean([learner.retrievability(l, current_time) for l in seen])
                step_retentions.append(float(step_r))

            per_ep.append(step_retentions)
        return np.array(per_ep)   # (N_EPISODES, MAX_STEPS)

    print("  Collecting GMT-SRS curves …")
    gmt_curves = _collect_curves(
        lambda: GMTScheduler(
            MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.3)),
            embeddings, l2i,
            transfer_lambda=0.3, spacing_k=SPACING_K, spacing_penalty=SPACING_PENALTY,
        ), seed_offset=6)

    print("  Collecting SM-2 curves …")
    sm2_curves = _collect_curves(
        lambda: SM2Scheduler.from_concept_stats(concept_stats),
        seed_offset=1)

    print("  Collecting KARL curves …")
    karl_curves = _collect_curves(
        lambda: KARLScheduler.build(df),
        seed_offset=5)

    steps = np.arange(1, MAX_STEPS + 1)
    fig, ax = plt.subplots(figsize=(9, 5))

    for curves, label, color in [
        (gmt_curves,  "GMT-SRS (proposed)",  C_PROPOSED),
        (sm2_curves,  "SM-2",                C_CLASSICAL),
        (karl_curves, "KARL",                "#7C3AED"),
    ]:
        mean = curves.mean(axis=0)
        se   = curves.std(axis=0) / np.sqrt(len(curves))
        ax.plot(steps, mean, color=color, linewidth=2.0, label=label)
        ax.fill_between(steps, mean - se, mean + se, color=color, alpha=0.15)

    ax.set_xlabel("Episode Step", fontsize=11)
    ax.set_ylabel("Mean Retention across Concept Pool", fontsize=11)
    ax.set_title("Retention Trajectory during Episode\n"
                 f"Mean ± 1 SE over {N_EPISODES} episodes", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)

    out = OUT / "retention_over_episode.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Figure 1: main results …")
    fig_main_results()

    print("Figure 2: transfer mechanism …")
    fig_transfer_mechanism()

    print("Figure 3: ablation …")
    fig_ablation()

    print("Figure 4: retention over episode …")
    fig_retention_over_episode()

    print("All figures saved to results/final/figures/")
