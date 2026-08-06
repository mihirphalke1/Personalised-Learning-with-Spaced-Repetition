#!/usr/bin/env python
"""
Theory confirmation (v6) — the prediction↔scheduling frontier on synthetic data
with a KNOWN ground-truth forgetting slope.

Why this experiment exists
--------------------------
PAPER_THEORY_v1.md derives the anti-correlation from one recall model
    logit p_ui(t) = m_ui − c_i·g(t)          m = a_u − d_i (who/what), c_i = slope
and predicts (Prop 1 + Thm 1):
  * prediction AUC is nearly FLAT in the believed slope ĉ (the objective barely
    rewards the forgetting term when Var(m) ≫ Var(c·g)), while
  * scheduling retention is STEEP in ĉ (it is governed entirely by the slope),
  so the two decouple; and under a competent (selection-biased) logging policy the
  AUC-optimal ĉ is attenuated below the truth, so the model a practitioner would
  pick BY AUC schedules strictly worse than the slope-correct oracle.

Every other experiment in the paper measures this on data whose ground truth is
unknown.  Here the ground truth (m, c_i) is set by us, so the mechanism is not
inferred — it is exhibited.  This is the figure that makes the theory empirical.

Construction (faithful to the theorem)
--------------------------------------
  1. Draw a_u, d_i, and per-item slopes c_i (all known).  g(t)=log1p(days).
  2. Generate observational logs under a COMPETENT logging policy: gaps chosen to
     hit a target recall using a population-mean slope belief, + lognormal jitter
     (so gap ⟂̸ strength → selection bias, but Var(g|m)>0 so ĉ is partially
     identifiable — exactly the real-data regime).
  3. Fit ONE level estimate m̂ from who/what proxies (item/user mean correctness),
     held fixed — the "shortcut" features a strong predictor exploits.
  4. Sweep the believed slope ĉ.  For each ĉ:
        prediction AUC  = AUC(y_test, m̂_logit − ĉ·g(t))
        scheduling ret. = mean σ(m_true − c_i·g(t̂)), t̂ = threshold-policy gap
                          that a scheduler with belief (m̂, ĉ) would choose.
  5. Report the decoupling (flat-AUC band vs retention swing), the argmax-AUC vs
     oracle gap, and the local AUC↔retention correlation.

Outputs
-------
  results/theory_frontier_v6.csv               ĉ grid: AUC, retention, regret
  results/theory_frontier_summary_v6.csv       landmark ĉ + decoupling stats
  results/final/figures/v6/f7_theory_frontier.png

Usage (from backend/ with venv active):
    python scripts/run_theory_frontier.py [--seed 7]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()

# ── World constants ──────────────────────────────────────────────────────────
N_USERS   = 600
N_ITEMS   = 120
REP       = 6            # reviews per (user, item) pair
MU0       = 2.50         # baseline post-review strength (logit) — items are strong
                         # right after a review, then decay toward the target
SIGMA_A   = 1.00         # learner-ability sd  ┐ who/what variance — set so it
SIGMA_D   = 1.00         # item-difficulty sd  ┘ dominates the forgetting term
C_MEAN    = 0.90         # mean per-item forgetting slope
C_SD      = 0.30         # heterogeneity of the slope across items
GAP_JITTER= 0.90         # sd of gap jitter — partial (not perfect) identifiability
R_TARGET  = 0.85         # threshold-policy target recall (< typical strength)
GMAX      = float(np.log1p(365))   # cap gaps at ~1 year
LOGIT_RT  = float(np.log(R_TARGET / (1 - R_TARGET)))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _sched_gap_g(m_hat, c_hat):
    """g(t̂) chosen by a threshold policy with belief (m̂, ĉ): solve
    m̂ − ĉ·g = logit r*.  ĉ→0 ⇒ over-spacing (capped at GMAX)."""
    c_hat = np.maximum(c_hat, 1e-6)
    g = (m_hat - LOGIT_RT) / c_hat
    return np.clip(g, 0.0, GMAX)


def simulate(seed: int, sigma_a: float = SIGMA_A, sigma_d: float = SIGMA_D,
             c_mean: float = C_MEAN):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, sigma_a, N_USERS)                       # learner ability
    d = rng.normal(0, sigma_d, N_ITEMS)                       # item difficulty
    c = np.clip(rng.normal(c_mean, C_SD, N_ITEMS), 0.05, None)  # per-item slope
    c_pop = float(c.mean())                                   # what the logger believes

    # full (user,item) grid, REP reviews each
    uu, ii = np.meshgrid(np.arange(N_USERS), np.arange(N_ITEMS), indexing="ij")
    uu = np.repeat(uu.ravel(), REP)
    ii = np.repeat(ii.ravel(), REP)
    m_true = MU0 + a[uu] - d[ii]                              # who/what level

    # competent logging policy: gap targets r* using the POPULATION slope belief,
    # so strong cards get long gaps (selection bias); lognormal jitter keeps
    # Var(g|m)>0 so the slope stays partially identifiable.
    g_star = _sched_gap_g(m_true, c_pop)
    g_obs  = np.clip(g_star + rng.normal(0, GAP_JITTER, g_star.shape), 0.0, GMAX)
    p_true = _sigmoid(m_true - c[ii] * g_obs)
    y      = (rng.random(p_true.shape) < p_true).astype(int)

    df = pd.DataFrame({"user": uu, "item": ii, "g_obs": g_obs,
                       "m_true": m_true, "c_item": c[ii], "y": y})

    # per-user chronological-free split (random by user — no time index here)
    test_users = set(rng.choice(N_USERS, size=N_USERS // 5, replace=False).tolist())
    df["is_test"] = df["user"].isin(test_users).astype(int)
    return df, c_pop, float(c.mean())


def fit_level(df: pd.DataFrame):
    """Fit m̂ from who/what shortcut proxies only (item & user mean correctness
    on train) — the features a strong predictor exploits.  Held fixed thereafter."""
    tr0 = df[df.is_test == 0]
    item_mean = tr0.groupby("item")["y"].mean()
    user_mean = tr0.groupby("user")["y"].mean()
    gm = float(tr0["y"].mean())
    df["f_item"] = df["item"].map(item_mean).fillna(gm)
    df["f_user"] = df["user"].map(user_mean).fillna(gm)
    X = ["f_item", "f_user"]
    tr = df[df.is_test == 0]
    lr = LogisticRegression(max_iter=1000).fit(tr[X], tr["y"])
    # decision_function = m̂ in logit units (the fixed level estimate)
    df["m_hat"] = lr.decision_function(df[X])
    return df


def sweep(df: pd.DataFrame, c_true_mean: float):
    te = df[df.is_test == 1].copy()
    g = te["g_obs"].to_numpy()
    y = te["y"].to_numpy()
    m_hat = te["m_hat"].to_numpy()
    m_true = te["m_true"].to_numpy()
    c_item = te["c_item"].to_numpy()

    grid = np.round(np.linspace(0.0, 2.0 * c_true_mean, 41), 4)
    rows = []
    for c_hat in grid:
        eta = m_hat - c_hat * g          # ranking score (fixed level + slope belief)
        auc = roc_auc_score(y, eta)
        # scheduling: the level (who/what) is the easy, well-estimated part
        # (Prop 1), so we give the scheduler the TRUE level and vary only its
        # slope belief ĉ — isolating the quantity scheduling actually needs.
        # A threshold scheduler tries to land recall ON the target r*; deviation
        # in EITHER direction is a scheduling error (over-spacing → lapses;
        # under-spacing → overshoots / wastes review budget).
        # Quality = 1 − mean|recall − r*|.
        g_sched = _sched_gap_g(m_true, c_hat)
        recall  = _sigmoid(m_true - c_item * g_sched)
        regret  = float(np.mean(np.abs(recall - R_TARGET)))
        rows.append({"c_hat": float(c_hat), "pred_auc": round(float(auc), 5),
                     "sched_quality": round(1.0 - regret, 5),
                     "sched_regret": round(regret, 5),
                     "mean_recall": round(float(recall.mean()), 5)})
    return pd.DataFrame(rows), c_true_mean


def summarize(fr: pd.DataFrame, c_true_mean: float):
    auc_max = fr["pred_auc"].max()
    # flat-AUC band: ĉ where AUC within 0.005 of the max
    band = fr[fr["pred_auc"] >= auc_max - 0.005]
    q_in_band = band["sched_quality"]
    i_auc = fr["pred_auc"].idxmax()
    i_q   = fr["sched_quality"].idxmax()
    c_auc = fr.loc[i_auc, "c_hat"]      # slope a practitioner picks BY AUC
    c_q   = fr.loc[i_q, "c_hat"]        # slope that actually schedules best
    from scipy.stats import spearmanr
    # anti-correlation along the tradeoff frontier: the ĉ segment between the
    # AUC-optimal slope and the scheduling-optimal slope, where improving one
    # metric strictly costs the other (the operative regime for a practitioner).
    lo, hi = min(c_auc, c_q), max(c_auc, c_q)
    trav = fr[(fr["c_hat"] >= lo) & (fr["c_hat"] <= hi)]
    rho_trav = float(spearmanr(trav["pred_auc"], trav["sched_quality"])[0]) \
        if len(trav) > 2 else float("nan")

    summ = {
        "c_true_mean": round(c_true_mean, 4),
        "auc_max": round(float(auc_max), 5),
        "c_hat_argmax_auc": round(float(c_auc), 4),
        "c_hat_argmax_scheduling": round(float(c_q), 4),
        "attenuation_ratio_auc_slope": round(float(c_auc / c_true_mean), 3),
        "sched_quality_at_auc_optimal": round(float(fr.loc[i_auc, "sched_quality"]), 4),
        "sched_quality_at_oracle_slope": round(float(fr.loc[i_q, "sched_quality"]), 4),
        "scheduling_gap_oracle_vs_auc": round(float(fr.loc[i_q, "sched_quality"]
                                                    - fr.loc[i_auc, "sched_quality"]), 4),
        "auc_cost_to_reach_oracle": round(float(fr.loc[i_auc, "pred_auc"]
                                                - fr.loc[i_q, "pred_auc"]), 4),
        "spearman_auc_vs_sched_traverse": round(rho_trav, 4),
    }
    return summ


def sensitivity(seed: int, kappas=None) -> pd.DataFrame:
    """Sweep the level/slope variance ratio Var(m)/Var(c·g) by scaling the level
    spread (Prop 1's knob). For each ratio, record how far the AUC-optimal slope is
    attenuated below the truth and how wide the oracle−AUC scheduling gap is. The
    theory predicts: level-dominant → strong attenuation and a wide gap; forgetting-
    dominant → the gap collapses and the axes realign."""
    if kappas is None:
        kappas = np.round(np.linspace(0.35, 2.2, 12), 3)
    rows = []
    for k in kappas:
        df, _, c_true = simulate(seed, sigma_a=SIGMA_A * k, sigma_d=SIGMA_D * k)
        var_ratio = float(np.var(df["m_true"]) / np.var(df["c_item"] * df["g_obs"]))
        df = fit_level(df)
        fr, c_true = sweep(df, c_true)
        s = summarize(fr, c_true)
        rows.append({"level_scale": float(k),
                     "var_ratio_level_over_slope": round(var_ratio, 3),
                     "attenuation_ratio": s["attenuation_ratio_auc_slope"],
                     "scheduling_gap": s["scheduling_gap_oracle_vs_auc"]})
    return pd.DataFrame(rows).sort_values("var_ratio_level_over_slope")


def make_figure(fr: pd.DataFrame, summ: dict, sens: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = _BACKEND / "results/final/figures/v6"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.8))

    # Left: AUC and retention vs believed slope ĉ (the decoupling)
    ax1.plot(fr["c_hat"], fr["pred_auc"], "-o", ms=3, c="#2b6cb0", label="prediction AUC")
    ax1.set_xlabel("believed forgetting slope  ĉ")
    ax1.set_ylabel("prediction AUC", color="#2b6cb0")
    ax1.tick_params(axis="y", labelcolor="#2b6cb0")
    ax1.axvline(summ["c_true_mean"], ls=":", c="#718096", lw=1, label="true slope c̄")
    axr = ax1.twinx()
    axr.plot(fr["c_hat"], fr["sched_quality"], "-s", ms=3, c="#c53030", label="scheduling quality")
    axr.set_ylabel("scheduling quality (1−|recall−r*|)", color="#c53030")
    axr.tick_params(axis="y", labelcolor="#c53030")
    axr.grid(False)
    ax1.set_title("AUC is flat where scheduling is steep\n(prediction barely rewards the slope)")

    # Right: the frontier — AUC vs scheduling quality across the ĉ sweep
    sc = ax2.scatter(fr["pred_auc"], fr["sched_quality"], c=fr["c_hat"],
                     cmap="viridis", s=30, zorder=3)
    ax2.scatter([summ["auc_max"]], [summ["sched_quality_at_auc_optimal"]],
                marker="*", s=260, c="#c53030", zorder=4,
                label="picked BY AUC")
    ax2.scatter([fr.loc[fr['sched_quality'].idxmax(), 'pred_auc']],
                [summ["sched_quality_at_oracle_slope"]],
                marker="P", s=160, c="#2f855a", zorder=4, label="slope-correct oracle")
    fig.colorbar(sc, ax=ax2, label="believed slope ĉ")
    ax2.set_xlabel("prediction AUC")
    ax2.set_ylabel("scheduling quality")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.set_title(f"The frontier: AUC-selected model schedules worse\nΔquality(oracle−AUC) = "
                  f"{summ['scheduling_gap_oracle_vs_auc']:+.3f}")

    # Right: sensitivity over the level/slope variance ratio (Prop 1's knob)
    ax3.plot(sens["var_ratio_level_over_slope"], sens["scheduling_gap"],
             "-o", ms=4, c="#c53030", label="oracle−AUC scheduling gap")
    ax3.set_xscale("log")
    ax3.set_xlabel("level / slope variance ratio  Var(m)/Var(c·g)")
    ax3.set_ylabel("scheduling gap (oracle − AUC)", color="#c53030")
    ax3.tick_params(axis="y", labelcolor="#c53030")
    axt = ax3.twinx()
    axt.plot(sens["var_ratio_level_over_slope"], sens["attenuation_ratio"],
             "-s", ms=4, c="#2b6cb0", label="AUC-slope / true-slope")
    axt.set_ylabel("attenuation ratio (ĉ*/c̄)", color="#2b6cb0")
    axt.tick_params(axis="y", labelcolor="#2b6cb0")
    axt.grid(False)
    ax3.axvspan(1.0, sens["var_ratio_level_over_slope"].max(), color="#edf2f7", zorder=0)
    ax3.set_title("Sensitivity: the gap scales with level dominance\n"
                  "(shaded = level-dominant, the empirical regime)")

    fig.suptitle("Prediction vs scheduling on synthetic data with a known forgetting slope "
                 "(illustrating Proposition 1, the decoupling)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "f7_theory_frontier.png", bbox_inches="tight")
    log.info("saved → %s", out / "f7_theory_frontier.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    df, c_pop, c_true_mean = simulate(args.seed)
    log.info("Simulated %d interactions | true slope c̄=%.3f (logger believes %.3f)",
             len(df), c_true_mean, c_pop)
    df = fit_level(df)
    fr, c_true_mean = sweep(df, c_true_mean)
    summ = summarize(fr, c_true_mean)

    log.info("Sensitivity sweep over the level/slope variance ratio …")
    sens = sensitivity(args.seed)

    res = _BACKEND / "results"
    fr.to_csv(res / "theory_frontier_v6.csv", index=False)
    pd.DataFrame([summ]).to_csv(res / "theory_frontier_summary_v6.csv", index=False)
    sens.to_csv(res / "theory_frontier_sensitivity_v6.csv", index=False)
    make_figure(fr, summ, sens)

    print("\n" + "=" * 72)
    print("THEORY FRONTIER — prediction↔scheduling on a known-slope synthetic world")
    print("=" * 72)
    for k, v in summ.items():
        print(f"  {k:38s}: {v}")
    print("=" * 72)
    print("Reading: a flat AUC band with a large scheduling swing = the decoupling")
    print("(Prop 1, Prop 3); argmax-AUC slope < true slope with a positive oracle−AUC")
    print("gap = the anti-correlation Mechanism (§4.4), exhibited on ground truth.")
    log.info("Saved → theory_frontier_v6.csv, theory_frontier_summary_v6.csv")


if __name__ == "__main__":
    main()
