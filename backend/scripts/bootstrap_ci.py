#!/usr/bin/env python
"""
Bootstrap 95% confidence intervals for harness AUC-ROC and Forgetting Rate.

Loads per-interaction prediction files from:
    backend/results/per_interaction_harness_v4/{method}.csv
    columns: student_id, R_pred, correct

Computes 1000 bootstrap resamples (resample interactions with replacement,
recompute AUC-ROC and forgetting rate each time).  Reports 95% CI via
the percentile method.

Outputs
-------
  backend/results/final/tables/bootstrap_ci_results.csv
    columns: method, metric, point_estimate, ci_lower, ci_upper

Usage (from backend/ with venv active):
    python scripts/bootstrap_ci.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

N_BOOTSTRAP       = 1_000
SEED              = 42
FORGETTING_THR    = 0.5
DATA_DIR          = _BACKEND / "results/per_interaction_harness_v4"

METHOD_FILES = {
    "SM-2":              "SM-2.csv",
    "HLR":               "HLR.csv",
    "DKVMN":             "DKVMN.csv",
    "DKT/DRL-SRS":       "DKT_DRL-SRS.csv",
    "KARL":              "KARL.csv",
    "Proposed (GMT-SRS)": "Proposed_GMT-SRS.csv",
}

# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap helper
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(
    R_pred: np.ndarray,
    y_true: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    rng: np.random.Generator = None,
) -> dict[str, tuple[float, float, float]]:
    """Return point estimate and 95% CI for AUC-ROC and forgetting rate."""
    n = len(R_pred)
    aucs, frs = [], []

    for _ in range(n_bootstrap):
        idx   = rng.integers(0, n, size=n)
        R_b   = R_pred[idx]
        y_b   = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(float(roc_auc_score(y_b, R_b)))
        frs.append(float(np.mean(R_b < FORGETTING_THR)))

    return {
        "auc_roc":        (float(roc_auc_score(y_true, R_pred)),
                           float(np.percentile(aucs, 2.5)),
                           float(np.percentile(aucs, 97.5))),
        "forgetting_rate": (float(np.mean(R_pred < FORGETTING_THR)),
                            float(np.percentile(frs, 2.5)),
                            float(np.percentile(frs, 97.5))),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

rng = np.random.default_rng(SEED)
rows: list[dict] = []

print(f"\nBootstrap CI  (n_bootstrap={N_BOOTSTRAP}, seed={SEED})\n")
print(f"{'Method':<25}  {'Metric':<16}  {'Point':>7}  {'CI 2.5%':>9}  {'CI 97.5%':>10}")
print("-" * 78)

for display_name, filename in METHOD_FILES.items():
    fpath = DATA_DIR / filename
    if not fpath.exists():
        print(f"  [MISSING] {fpath} — skipping")
        continue

    data   = pd.read_csv(fpath)
    R_pred = data["R_pred"].to_numpy(dtype=float)
    y_true = data["correct"].to_numpy(dtype=int)

    cis = bootstrap_ci(R_pred, y_true, rng=rng)

    for metric, (pt, lo, hi) in cis.items():
        rows.append({
            "method":         display_name,
            "metric":         metric,
            "point_estimate": round(pt, 4),
            "ci_lower":       round(lo, 4),
            "ci_upper":       round(hi, 4),
        })
        print(f"{display_name:<25}  {metric:<16}  {pt:>7.4f}  {lo:>9.4f}  {hi:>10.4f}")

print()

# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────

out_dir  = _BACKEND / "results/final/tables"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "bootstrap_ci_results.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)
print(f"Saved → {out_path}")
