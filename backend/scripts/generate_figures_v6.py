#!/usr/bin/env python
"""
v6 consolidation figures.

  F1  anti-correlation scatter — prediction AUC vs scheduling retention, under
      the original memory-model simulator AND the independent BKT simulator
      (proves the anti-correlation is not a simulator artifact).
  F2  mechanism — standardised who / what / forgetting coefficients across
      ASSISTments / Duolingo / Anki (difficulty+ability dominate; forgetting
      grows only where a scheduler created it).
  F3  forgetting gradient — the (best) forgetting model vs a difficulty prior at
      predicting recall (prior wins on Duolingo, forgetting wins on Anki).

Output: results/final/figures/v6/{f1_anticorrelation,f2_mechanism,f3_gradient}.png
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

R = _BACKEND / "results"
OUT = R / "final/figures/v6"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def _scatter(ax, x, y, labels, title):
    ax.scatter(x, y, s=45, c="#2b6cb0", zorder=3)
    for xi, yi, l in zip(x, y, labels):
        ax.annotate(l, (xi, yi), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    # trend line
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(min(x), max(x), 50)
    ax.plot(xs, a + b * xs, "--", c="#c53030", lw=1.3, zorder=2)
    rho, _ = spearmanr(x, y)
    ax.set_title(f"{title}\nSpearman ρ = {rho:+.3f}", fontsize=10)
    ax.set_xlabel("Recall-prediction accuracy (held-out AUC)")


def fig1():
    g = pd.read_csv(R / "phase1_gate_panel_v6.csv")
    b = pd.read_csv(R / "phase2b_independent_sim_v6.csv")
    c = pd.read_csv(R / "phase2c_actr_sim_v6.csv")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.6))
    _scatter(a1, g["Pred_AUC"].values, g["Sched_Retention"].values, g["Method"].values,
             "Family 1 — memory-model sim\n(continuous S/D, exponential)")
    a1.set_ylabel("Scheduling quality (final retention)")
    _scatter(a2, b["Pred_AUC"].values, b["BKT_Sched_Retention"].values, b["Method"].values,
             "Family 2 — BKT sim\n(discrete knowledge, geometric)")
    a2.set_ylabel("Scheduling quality (BKT retention)")
    _scatter(a3, c["Pred_AUC"].values, c["ACTR_Sched_Retention"].values, c["Method"].values,
             "Family 3 — ACT-R sim\n(multi-trace power-law)")
    a3.set_ylabel("Scheduling quality (ACT-R retention)")
    fig.suptitle("Prediction ≠ Scheduling: better recall predictors schedule worse — under THREE independent simulator families",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "f1_anticorrelation.png", bbox_inches="tight")
    print("saved f1_anticorrelation.png")


def fig2():
    m = pd.read_csv(R / "mechanism_crossdataset_v6.csv").set_index("dataset")
    order = ["ASSISTments", "Duolingo", "Anki"]
    feats = [("coef_item_difficulty", "item difficulty\n(what)"),
             ("coef_user_ability", "student ability\n(who)"),
             ("coef_log_gap", "forgetting / gap\n(when)")]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    w = 0.25
    x = np.arange(len(feats))
    colors = {"ASSISTments": "#a0aec0", "Duolingo": "#4299e1", "Anki": "#c53030"}
    for i, ds in enumerate(order):
        vals = [abs(m.loc[ds, f]) for f, _ in feats]
        ax.bar(x + (i - 1) * w, vals, w, label=ds, color=colors[ds])
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in feats])
    ax.set_ylabel("|standardised logistic coefficient|")
    ax.set_title("Recall is a who/what problem — forgetting matters only where a scheduler created it\n"
                 "(forgetting coefficient: ASSISTments −0.02 → Duolingo −0.05 → Anki −0.37)", fontsize=9.5)
    ax.legend(title="dataset")
    fig.tight_layout()
    fig.savefig(OUT / "f2_mechanism.png", bbox_inches="tight")
    print("saved f2_mechanism.png")


def fig3():
    # forgetting model = best per-dataset memory model; prior = identical difficulty-only AUC (mechanism script)
    prior = pd.read_csv(R / "mechanism_crossdataset_v6.csv").set_index("dataset")["auc_difficulty_only"]
    forget = {"ASSISTments": 0.627, "Duolingo": 0.537, "Anki": 0.673}   # MemoryModel / MemoryModel / FSRS
    order = ["ASSISTments", "Duolingo", "Anki"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(order)); w = 0.36
    fv = [forget[d] for d in order]; pv = [float(prior[d]) for d in order]
    ax.bar(x - w/2, fv, w, label="forgetting model", color="#c53030")
    ax.bar(x + w/2, pv, w, label="difficulty prior", color="#a0aec0")
    for xi, f, p in zip(x, fv, pv):
        if abs(f - p) < 0.005:
            txt, col = "≈ tie", "#4a5568"
        elif f > p:
            txt, col = "▲ forgetting wins", "#c53030"
        else:
            txt, col = "▲ prior wins", "#4a5568"
        ax.annotate(txt, (xi, max(f, p) + 0.004), ha="center", fontsize=8, color=col)
    ax.set_xticks(x); ax.set_xticklabels(order)
    ax.set_ylim(0.5, 0.72)
    ax.set_ylabel("held-out recall AUC")
    ax.set_title("Forgetting only beats a difficulty prior once a scheduler spaced the reviews\n"
                 "(synthetic → massed practice → scheduler-spaced)", fontsize=9.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "f3_gradient.png", bbox_inches="tight")
    print("saved f3_gradient.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    print(f"→ {OUT}")
