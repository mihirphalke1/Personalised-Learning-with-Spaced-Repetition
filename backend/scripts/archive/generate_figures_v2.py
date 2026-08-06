#!/usr/bin/env python
"""
Generate four publication-ready figures for the v2 evaluation (GMT-SRS).

Figures
-------
  1. main_results_v2.png       Two-panel bar chart: simulation final retention
                                (left) and harness AUC-ROC (right), all six methods.
  2. transfer_mechanism.png    Two-panel: reviewed concept + three neighbours with
                                transfer enabled (left) vs disabled (right).
  3. ablation_v2.png           Horizontal bar: final retention for three ablation
                                variants (full, no-transfer, random-attention).
  4. retention_over_episode.png  Per-step mean retention ± 1 SE for proposed system,
                                SM-2, and KARL over 40 episode steps.

Expensive data (per-step curves) is cached to results/figures_v2_cache.json.

Usage (from backend/ with venv active):
    python scripts/generate_figures_v2.py
    python scripts/generate_figures_v2.py --no-cache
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
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator

from src.memory.memory_model import (
    MemoryModel, MemoryParams, _build_concept_stats,
)
from src.baselines.gmt_srs import GMTScheduler
from src.baselines.sm2 import SM2Scheduler
from src.baselines.karl import KARLScheduler
from src.cognitive_load.estimator import CognitiveLoadEstimator
from src.reinforcement_learning.simulated_learner import SimulatedLearner


# ─────────────────────────────────────────────────────────────────────────────
# Visual identity (consistent across all figures)
# ─────────────────────────────────────────────────────────────────────────────

C_PROPOSED  = "#1D4ED8"   # strong blue  — proposed system
C_CLASSICAL = "#059669"   # teal-green   — SM-2, HLR
C_DEEP      = "#D97706"   # amber        — DKVMN, DKT, KARL
C_GRAY      = "#6B7280"   # neutral gray

GROUP_COLOR = {
    "Classical":      C_CLASSICAL,
    "Deep":           C_DEEP,
    "Deep/Retrieval": C_DEEP,
    "Proposed":       C_PROPOSED,
}

# Transfer figure shades for neighbours
_NEIGHBOR_COLORS = ["#0EA5E9", "#38BDF8", "#BAE6FD"]   # sky-blue gradient
_NEIGHBOR_LABELS = ["high sim", "medium sim", "low sim"]

FIG_DIR   = _BACKEND / "results" / "figures"
CACHE_F   = _BACKEND / "results" / "figures_v2_cache.json"

_T0       = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
N_EP      = 100
MAX_STEPS = 40
WARMUP_N  = 8
SEED_BASE = 40_000    # distinct from all prior evaluation seeds


# ─────────────────────────────────────────────────────────────────────────────
# Style helpers
# ─────────────────────────────────────────────────────────────────────────────

def _setup() -> None:
    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.size":         9,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "xtick.major.size":  3,
        "ytick.major.size":  3,
        "legend.frameon":    False,
        "legend.fontsize":   8,
        "figure.dpi":        150,
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> None:
    p = FIG_DIR / name
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved → {p}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared artefact loader (called once)
# ─────────────────────────────────────────────────────────────────────────────

def _load_artefacts():
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    concept_stats = _build_concept_stats(df)
    all_labels    = list(concept_stats.keys())

    ckpt         = torch.load(_BACKEND / "results/gat_encoder.pt",
                              map_location="cpu", weights_only=False)
    embeddings   = ckpt["embeddings"].numpy()
    node_labels  = list(ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}

    learner  = SimulatedLearner.load(
        str(_BACKEND / "results/simulated_learner.json"), df=df
    )
    load_est = CognitiveLoadEstimator.load(
        str(_BACKEND / "results/cognitive_load_estimator.json")
    )
    return df, concept_stats, all_labels, embeddings, label_to_idx, learner, load_est


def _fresh_gmt(concept_stats, embeddings, label_to_idx, lam=0.3, random_attn=False, rng_seed=0):
    mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=lam))
    if random_attn:
        rng  = np.random.default_rng(rng_seed)
        emb  = rng.standard_normal(embeddings.shape).astype(np.float32)
        nrm  = np.linalg.norm(emb, axis=1, keepdims=True)
        emb  = emb / (nrm + 1e-9)
        return GMTScheduler(mm, emb, label_to_idx, transfer_lambda=lam)
    return GMTScheduler(mm, embeddings, label_to_idx, transfer_lambda=lam)


# ─────────────────────────────────────────────────────────────────────────────
# Per-step retention curve runner
# ─────────────────────────────────────────────────────────────────────────────

def _step_curves(
    sched,
    learner: SimulatedLearner,
    load_est: CognitiveLoadEstimator,
    all_labels: list[str],
    concept_stats,
    embeddings,
    label_to_idx,
    sched_factory=None,    # callable() → fresh sched per episode; or None to reuse
) -> np.ndarray:
    """Run N_EP episodes; return (N_EP, MAX_STEPS) mean-R array (learner's R)."""
    curves = np.zeros((N_EP, MAX_STEPS))
    has_select = hasattr(sched, "select") and callable(sched.select)

    for ep in range(N_EP):
        if sched_factory is not None:
            sched = sched_factory()
            has_select = hasattr(sched, "select") and callable(sched.select)

        student_id = SEED_BASE * 100 + ep
        ep_rng     = np.random.default_rng(SEED_BASE + ep)
        learner.reset(student_id=student_id)
        learner.rng = np.random.default_rng(SEED_BASE + ep + 100_000)
        load_est.reset()
        seen: list[str] = []

        # Warmup
        for i, label in enumerate(
            ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        ):
            t    = _T0 + timedelta(days=-(WARMUP_N - i))
            resp = learner.respond(label, t)
            sched.update(student_id, label, resp.correct, resp.rt_ms, t)
            seen.append(label)

        current_time = _T0
        for step in range(MAX_STEPS):
            # Record true mean R across seen pool (from the learner's MemoryModel)
            rs = [learner.retrievability(l, current_time) for l in seen]
            curves[ep, step] = float(np.mean(rs))

            if has_select:
                concept, _ = sched.select(student_id, seen, current_time)
            else:
                r_est   = {l: sched.retrievability(student_id, l, current_time) for l in seen}
                concept = min(r_est, key=r_est.get)

            resp = learner.respond(concept, current_time)
            load_est.observe(concept, resp.rt_ms, resp.correct)
            sched.update(student_id, concept, resp.correct, resp.rt_ms, current_time)
            current_time += timedelta(days=1)

    return curves


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — main_results_v2
# ─────────────────────────────────────────────────────────────────────────────

def fig_main_results() -> None:
    harness = pd.read_csv(_BACKEND / "results/harness_results_v2.csv")
    sim     = pd.read_csv(_BACKEND / "results/simulation_results_v2.csv")

    # Sort both tables by simulation retention (descending) for a consistent ordering
    order  = sim.sort_values("Avg Final Retention", ascending=False)["Method"].tolist()
    colors = [GROUP_COLOR[harness.loc[harness["Method"] == m, "Group"].iloc[0]]
              for m in order]

    ret_vals = [sim.loc[sim["Method"] == m, "Avg Final Retention"].iloc[0] for m in order]
    auc_vals = [harness.loc[harness["Method"] == m, "AUC-ROC"].iloc[0] for m in order]

    short_names = {
        "Proposed (GMT-SRS)":  "Proposed\n(GMT-SRS)",
        "SM-2":                "SM-2",
        "HLR":                 "HLR",
        "KARL":                "KARL",
        "DKT/DRL-SRS":         "DKT",
        "DKVMN":               "DKVMN",
        "Proposed (GAT+Mem+RL)": "Old\nProposed",
    }
    xlabels = [short_names.get(m, m) for m in order]

    x   = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    fig.subplots_adjust(wspace=0.40)

    def _draw_panel(ax, vals, ylabel, title, ylim, baseline=None):
        bars = ax.bar(x, vals, color=colors, width=0.58, zorder=3,
                      edgecolor="white", linewidth=0.6)
        if baseline is not None:
            ax.axhline(baseline, color="#9CA3AF", lw=0.9, ls="--", zorder=2)
        for bar, label in zip(bars, order):
            if "GMT-SRS" in label or "Proposed (GMT" in label:
                bar.set_edgecolor("#1E3A8A")
                bar.set_linewidth(1.8)
        # Value labels above each bar
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7, color="#374151")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9, pad=7, fontweight="semibold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linewidth=0.4, color="#E5E7EB", zorder=0)

    _draw_panel(ax1, ret_vals, "Final Retention (simulation)",
                "(a) Scheduling Quality", (0.00, 0.58))
    _draw_panel(ax2, auc_vals, "AUC-ROC (harness)",
                "(b) R-Prediction Accuracy", (0.50, 0.82))

    legend_patches = [
        mpatches.Patch(facecolor=C_PROPOSED,  edgecolor="#1E3A8A", lw=1.5, label="Proposed"),
        mpatches.Patch(color=C_CLASSICAL, label="Classical"),
        mpatches.Patch(color=C_DEEP,      label="Deep"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", ncol=3,
               fontsize=8, bbox_to_anchor=(0.5, 1.03))
    _save(fig, "main_results_v2.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — transfer_mechanism
# ─────────────────────────────────────────────────────────────────────────────

def fig_transfer_mechanism(embeddings: np.ndarray, label_to_idx: dict) -> None:
    # ── Find (A, B_high, B_med, B_low) ───────────────────────────────────────
    norms   = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_n   = embeddings / (norms + 1e-9)
    sim_mat = emb_n @ emb_n.T                # (N, N)
    np.fill_diagonal(sim_mat, -1.0)

    # Pick A = the node with the highest max-sim to any neighbour
    max_sims = sim_mat.max(axis=1)
    a_idx    = int(np.argmax(max_sims))
    sims_a   = sim_mat[a_idx].copy()

    labels_list = list(label_to_idx.keys())  # ordered by idx (same order as embeddings)

    # Bucket neighbours by similarity
    def _pick(lo, hi):
        mask = (sims_a >= lo) & (sims_a < hi)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            # widen bracket
            lo2, hi2 = max(lo - 0.15, -1.0), min(hi + 0.15, 1.0)
            idxs = np.where((sims_a >= lo2) & (sims_a < hi2))[0]
        return int(idxs[np.argmax(sims_a[idxs])])  # highest within bucket

    b_high = _pick(0.90, 1.00)
    b_med  = _pick(0.60, 0.80)
    b_low  = _pick(0.20, 0.45)

    label_a = labels_list[a_idx]
    label_bh = labels_list[b_high]
    label_bm = labels_list[b_med]
    label_bl = labels_list[b_low]

    sim_h = float(sim_mat[a_idx, b_high])
    sim_m = float(sim_mat[a_idx, b_med])
    sim_l = float(sim_mat[a_idx, b_low])

    STUDENT   = 9999
    N_DAYS    = 30
    all_used  = {label_a: a_idx, label_bh: b_high, label_bm: b_med, label_bl: b_low}
    t0        = datetime(2024, 1, 1, tzinfo=timezone.utc)

    generic_stat_map = {
        lbl: type("CS", (), {
            "mean_accuracy": 0.65, "median_rt_ms": 30_000.0,
            "iqr_rt_ms": 30_000.0, "n_interactions": 1000,
            "n_students": 100, "mean_d0": 0.35,
        })()
        for lbl in all_used
    }

    def _simulate(lam: float) -> dict[str, list[float]]:
        from src.memory.memory_model import MemoryModel, MemoryParams, ConceptStats
        concept_stats_local = {
            lbl: ConceptStats(
                concept_label=lbl, mean_accuracy=0.65, median_rt_ms=30_000.0,
                iqr_rt_ms=30_000.0, n_interactions=1000, n_students=100,
            )
            for lbl in all_used
        }
        mm = MemoryModel(concept_stats_local, MemoryParams(transfer_lambda=lam))
        if lam > 0:
            mm.attach_transfer_graph(embeddings, label_to_idx)

        # Day 0: seed all four concepts
        for lbl in all_used:
            mm.update(STUDENT, lbl, correct=1, rt_ms=30_000.0, timestamp=t0)

        trajs: dict[str, list[float]] = {lbl: [] for lbl in all_used}
        for day in range(1, N_DAYS + 1):
            # Review only concept A on days 1-30
            mm.update(STUDENT, label_a, correct=1, rt_ms=30_000.0,
                      timestamp=t0 + timedelta(days=day))
            query_t = t0 + timedelta(days=day, hours=12)
            for lbl in all_used:
                trajs[lbl].append(mm.retrievability(STUDENT, lbl, query_t))
        return trajs

    traj_on  = _simulate(lam=0.3)
    traj_off = _simulate(lam=0.0)

    days = list(range(1, N_DAYS + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    _a_lbl   = label_a[:22] + "…" if len(label_a) > 22 else label_a
    _bh_lbl  = f"Neighbour (cos={sim_h:.2f})"
    _bm_lbl  = f"Neighbour (cos={sim_m:.2f})"
    _bl_lbl  = f"Neighbour (cos={sim_l:.2f})"

    def _draw(ax, trajs, title):
        ax.plot(days, trajs[label_a],  color=C_PROPOSED,          lw=2.0,
                label=f"Reviewed: {_a_lbl}")
        ax.plot(days, trajs[label_bh], color=_NEIGHBOR_COLORS[0],  lw=1.5, ls="-",
                label=_bh_lbl)
        ax.plot(days, trajs[label_bm], color=_NEIGHBOR_COLORS[1],  lw=1.5, ls="--",
                label=_bm_lbl)
        ax.plot(days, trajs[label_bl], color=_NEIGHBOR_COLORS[2],  lw=1.2, ls=":",
                label=_bl_lbl)
        ax.axhline(0.5, color="#9CA3AF", lw=0.7, ls="--", zorder=0)
        ax.text(N_DAYS * 0.97, 0.52, "R=0.5", fontsize=7, color="#9CA3AF", ha="right")
        ax.set_xlabel("Days", fontsize=9)
        ax.set_xlim(1, N_DAYS)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.grid(linewidth=0.4, color="#E5E7EB", zorder=0)
        ax.set_title(title, fontsize=9, pad=7, fontweight="semibold")
        ax.legend(fontsize=7.5, loc="lower left")

    _draw(ax1, traj_on,  "(a) With transfer  (λ = 0.3)")
    _draw(ax2, traj_off, "(b) Without transfer  (λ = 0)")
    ax1.set_ylabel("Retrievability R(t)", fontsize=9)

    # Annotate the gap on panel (a)
    gap_day = 15
    r_bh_on  = traj_on[label_bh][gap_day - 1]
    r_bh_off = traj_off[label_bh][gap_day - 1]
    ax1.annotate(
        f"transfer lift\n+{r_bh_on - r_bh_off:.2f}",
        xy=(gap_day, r_bh_on), xytext=(gap_day + 4, r_bh_on + 0.06),
        fontsize=7.5, color=_NEIGHBOR_COLORS[0],
        arrowprops=dict(arrowstyle="->", color=_NEIGHBOR_COLORS[0], lw=0.8),
    )

    fig.suptitle("Cross-concept memory transfer via GAT attention",
                 fontsize=10, fontweight="bold", y=1.02)
    _save(fig, "transfer_mechanism.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — ablation_v2
# ─────────────────────────────────────────────────────────────────────────────

def fig_ablation_v2() -> None:
    abl = pd.read_csv(_BACKEND / "results/ablation_results_v2.csv")

    # Order: best to worst on final retention
    abl = abl.sort_values("Avg Final Retention", ascending=True).reset_index(drop=True)

    short_names = {
        "Full GMT-SRS (λ=0.3, GAT)": "Full GMT-SRS\n(λ=0.3, GAT attention)",
        "No transfer (λ=0)":          "No transfer\n(λ=0, direct-gain only)",
        "Random attention (λ=0.3)":   "Random attention\n(λ=0.3, random weights)",
    }
    labels  = [short_names.get(v, v) for v in abl["Variant"]]
    ret_vals = abl["Avg Final Retention"].tolist()
    rew_vals = abl["Avg Episode Reward"].tolist()

    # Colors: full = proposed blue, no-transfer = teal (it's the winner), random = amber
    bar_colors = [C_PROPOSED, C_CLASSICAL, C_DEEP]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.0))
    fig.subplots_adjust(wspace=0.42)

    y = np.arange(len(labels))

    def _hbar(ax, vals, xlabel, title, color_idx=None):
        cols = [bar_colors[i] for i in range(len(labels))]
        bars = ax.barh(y, vals, color=cols, height=0.52, zorder=3,
                       edgecolor="white", linewidth=0.5)
        # Highlight the best bar with a border
        best_i = int(np.argmax(vals))
        bars[best_i].set_edgecolor("#1F2937")
        bars[best_i].set_linewidth(1.6)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=9, pad=7, fontweight="semibold")
        ax.grid(axis="x", linewidth=0.4, color="#E5E7EB", zorder=0)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + max(vals) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8, color="#374151")
        ax.set_xlim(0, max(vals) * 1.22)

    _hbar(ax1, ret_vals, "Avg Final Retention", "(a) Scheduling quality")
    _hbar(ax2, rew_vals, "Avg Episode Reward",  "(b) Episode reward")

    # Annotating the inversion finding
    ax1.annotate(
        "transfer\nhurts here →",
        xy=(ret_vals[0], y[0]),
        xytext=(ret_vals[0] - 0.14, y[0] + 0.55),
        fontsize=7, color="#6B7280", style="italic",
        arrowprops=dict(arrowstyle="->", color="#9CA3AF", lw=0.7),
    )

    legend_patches = [
        mpatches.Patch(color=C_PROPOSED,  label="Full GMT-SRS"),
        mpatches.Patch(color=C_CLASSICAL, label="No transfer"),
        mpatches.Patch(color=C_DEEP,      label="Random attention"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", ncol=3,
               fontsize=8, bbox_to_anchor=(0.5, 1.06))
    _save(fig, "ablation_v2.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — retention_over_episode
# ─────────────────────────────────────────────────────────────────────────────

def fig_retention_over_episode(
    cache: dict,
    force: bool,
    concept_stats,
    all_labels,
    embeddings,
    label_to_idx,
    learner,
    load_est,
    df,
) -> dict:
    """Per-step mean retention ± 1 SE for GMT-SRS, SM-2, KARL."""
    key = "step_curves_v2"

    if key not in cache or force:
        print(f"  Computing per-step curves ({N_EP} eps × 3 methods) …")

        # ── GMT-SRS ──────────────────────────────────────────────────────────
        print("    GMT-SRS …")
        gmt = _fresh_gmt(concept_stats, embeddings, label_to_idx, lam=0.3)
        curves_gmt = _step_curves(
            gmt, learner, load_est, all_labels,
            concept_stats, embeddings, label_to_idx,
            sched_factory=lambda: _fresh_gmt(
                concept_stats, embeddings, label_to_idx, lam=0.3
            ),
        )

        # ── SM-2 ─────────────────────────────────────────────────────────────
        print("    SM-2 …")
        mm_sm2  = MemoryModel(concept_stats)
        sm2_sched = SM2Scheduler.from_concept_stats(concept_stats)
        curves_sm2 = _step_curves(
            sm2_sched, learner, load_est, all_labels,
            concept_stats, embeddings, label_to_idx,
        )

        # ── KARL ─────────────────────────────────────────────────────────────
        print("    KARL (encoding labels …) …")
        karl = KARLScheduler.build(df)
        curves_karl = _step_curves(
            karl, learner, load_est, all_labels,
            concept_stats, embeddings, label_to_idx,
        )

        cache[key] = {
            "gmt":  curves_gmt.tolist(),
            "sm2":  curves_sm2.tolist(),
            "karl": curves_karl.tolist(),
        }

    data  = cache[key]
    steps = np.arange(1, MAX_STEPS + 1)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))

    plot_specs = [
        ("Proposed (GMT-SRS)", np.array(data["gmt"]),  C_PROPOSED,  "-",  2.0),
        ("SM-2 (best classical)", np.array(data["sm2"]),  C_CLASSICAL, "--", 1.6),
        ("KARL (best deep)",   np.array(data["karl"]), C_DEEP,      "-.", 1.5),
    ]
    for label, arr, color, ls, lw in plot_specs:
        mu = arr.mean(axis=0)
        se = arr.std(axis=0) / np.sqrt(N_EP)
        ax.plot(steps, mu, color=color, ls=ls, lw=lw, label=label, zorder=4)
        ax.fill_between(steps, mu - se, mu + se,
                        color=color, alpha=0.12, zorder=3)

    ax.set_xlabel("Episode step (day)", fontsize=9)
    ax.set_ylabel("Mean retrievability across seen concepts", fontsize=9)
    ax.set_title("Retention trajectory over a study session\n"
                 f"({N_EP} episodes, warmup_n = {WARMUP_N})",
                 fontsize=9, pad=7, fontweight="semibold")
    ax.set_xlim(1, MAX_STEPS)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(linewidth=0.4, color="#E5E7EB", zorder=0)
    ax.legend(loc="upper right", fontsize=8)

    # Annotate final retention values at step 40
    for label, arr, color, _, _ in plot_specs:
        mu_final = float(np.array(data[
            "gmt" if "GMT" in label else "sm2" if "SM-2" in label else "karl"
        ])[:, -1].mean())
        ax.text(MAX_STEPS + 0.3, mu_final, f"{mu_final:.3f}",
                va="center", fontsize=7.5, color=color)

    _save(fig, "retention_over_episode.png")
    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_cache() -> dict:
    if CACHE_F.exists():
        return json.loads(CACHE_F.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_F.write_text(json.dumps(cache, indent=2))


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

    print("Loading shared artefacts …")
    df, concept_stats, all_labels, embeddings, label_to_idx, learner, load_est \
        = _load_artefacts()

    print("\nFigure 1 — main_results_v2.png")
    fig_main_results()

    print("\nFigure 2 — transfer_mechanism.png")
    fig_transfer_mechanism(embeddings, label_to_idx)

    print("\nFigure 3 — ablation_v2.png")
    fig_ablation_v2()

    print("\nFigure 4 — retention_over_episode.png")
    cache = fig_retention_over_episode(
        cache, force, concept_stats, all_labels,
        embeddings, label_to_idx, learner, load_est, df,
    )
    _save_cache(cache)

    print(f"\nAll four figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
