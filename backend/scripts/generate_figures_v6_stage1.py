#!/usr/bin/env python
"""
Stage-1 real-log figures for the paper.

  F4  real-log scheduling competence — prediction AUC vs de-confounded scheduling
      competence on 298k real Anki reviews (no simulator). The time-blind
      DifficultyPrior sits at (0.645, 0.000): a strong predictor with zero
      scheduling value — the thesis on real outcomes.
  F5  selection bias — why raw logs hide scheduling. Raw recall is ~flat across
      interval buckets ONLY because the scheduler gave long intervals to strong
      cards (mean past-recall rises); de-confounding recovers a negative
      forgetting slope (corr = -0.085).

Output: results/final/figures/v6/{f4_reallog_competence,f5_selection_bias}.png
"""

from __future__ import annotations

import glob, sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = _BACKEND / "results"
OUT = R / "final/figures/v6"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def fig4():
    d = pd.read_csv(R / "anki_ope_v6.csv")
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for _, r in d.iterrows():
        is_ctrl = r["Method"] == "DifficultyPrior"
        ax.scatter(r["Pred_AUC"], r["Sched_Competence"],
                   s=130 if is_ctrl else 70,
                   c="#c53030" if is_ctrl else "#2b6cb0",
                   marker="*" if is_ctrl else "o", zorder=3,
                   edgecolors="black" if is_ctrl else "none", linewidths=0.8)
        dy = -0.004 if is_ctrl else 0.0015
        ax.annotate(r["Method"], (r["Pred_AUC"], r["Sched_Competence"]),
                    fontsize=8.5, xytext=(6, dy * 1000), textcoords="offset points")
    ax.axhline(0, color="#718096", lw=1.0, ls="--")
    ax.annotate("time-blind predictor:\nstrong recall (AUC 0.645),\nZERO scheduling value",
                (0.645, 0.0), xytext=(0.60, 0.017),
                fontsize=8.5, color="#c53030",
                arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.1))
    ax.set_xlabel("Recall-prediction accuracy (held-out AUC, real Anki)")
    ax.set_ylabel("Scheduling competence (de-confounded AUC lift)")
    ax.set_title("Real logs, no simulator: prediction skill ≠ scheduling skill\n"
                 "(298k Anki reviews; competence = interval signal beyond card-state)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "f4_reallog_competence.png", bbox_inches="tight")
    print("saved f4_reallog_competence.png")


def _load_anki(n=15, cap=40_000):
    fr = []
    for f in sorted(glob.glob(str(_BACKEND / "data/raw/anki_full/**/*.tsv"), recursive=True))[:n]:
        t = pd.read_csv(f, sep="\t").iloc[:cap]
        fr.append(t)
    d = pd.concat(fr, ignore_index=True)
    d = d.sort_values(["card_id", "review_time"]).reset_index(drop=True)
    gc = d.groupby("card_id", sort=False)
    pn = gc.cumcount(); pc = gc["y"].cumsum() - d["y"]
    d["pn"] = pn
    d["prr"] = (pc / pn.replace(0, np.nan)).fillna(d["y"].mean())
    return d[d["pn"] >= 1].copy()


def fig5():
    d = _load_anki()
    edges = [0, 1, 3, 7, 14, 30, 90, 10000]
    labels = ["<1d", "1–3d", "3–7d", "7–14d", "14–30d", "30–90d", "90d+"]
    d["bucket"] = pd.cut(d["delta_t"], edges, labels=labels)
    g = d.groupby("bucket", observed=True).agg(recall=("y", "mean"),
                                               past=("prr", "mean"),
                                               n=("y", "size"))
    x = np.arange(len(g))
    fig, ax1 = plt.subplots(figsize=(8.2, 5.0))
    ax1.plot(x, g["recall"].values, "-o", color="#2b6cb0", lw=2, label="realized recall (flat!)")
    ax1.set_ylabel("Realized recall rate", color="#2b6cb0")
    ax1.tick_params(axis="y", labelcolor="#2b6cb0")
    ax1.set_ylim(0.4, 1.0)
    ax2 = ax1.twinx()
    ax2.plot(x, g["past"].values, "--s", color="#c53030", lw=2, label="mean past-recall of the cards")
    ax2.set_ylabel("Mean past-recall of reviewed cards (card strength)", color="#c53030")
    ax2.tick_params(axis="y", labelcolor="#c53030")
    ax2.set_ylim(0.4, 1.0)
    ax2.grid(False)
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_xlabel("Actual review interval (Δt)")
    ax1.set_title("Why raw logs hide scheduling: recall stays flat as intervals grow —\n"
                  "because the scheduler gave long intervals to strong cards (selection bias).\n"
                  "De-confounded forgetting slope: corr(I_resid, y_resid) = −0.085",
                  fontsize=9.5)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "f5_selection_bias.png", bbox_inches="tight")
    print("saved f5_selection_bias.png")


if __name__ == "__main__":
    fig4(); fig5()
    print(f"→ {OUT}")
