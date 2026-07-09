#!/usr/bin/env python
"""
Paired Wilcoxon signed-rank significance tests for GMT-SRS v4 results.

Loads backend/results/per_episode_retention_v4.csv (produced by run_evaluation_v4.py)
and runs paired Wilcoxon tests between GMT-SRS and each baseline / ablation variant
(same episode indices = paired observations across 100 episodes).

Outputs
-------
  backend/results/final/tables/significance_results.csv
    columns: comparison, statistic, p_value, median_diff

Usage (from backend/ with venv active):
    python scripts/significance_tests.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(_BACKEND / "results/per_episode_retention_v4.csv")

def _ep_array(method: str) -> np.ndarray:
    """Return 100-float array of final_retention values, sorted by episode."""
    sub = df[df["method"] == method].sort_values("episode")
    arr = sub["final_retention"].to_numpy(dtype=float)
    assert len(arr) == 100, f"Expected 100 episodes for '{method}', got {len(arr)}"
    return arr

gmt = _ep_array("Proposed (GMT-SRS)")

# ─────────────────────────────────────────────────────────────────────────────
# Comparisons: GMT-SRS vs baselines (main table)
# ─────────────────────────────────────────────────────────────────────────────

BASELINE_COMPARISONS = [
    ("GMT-SRS vs SM-2",        "SM-2"),
    ("GMT-SRS vs HLR",         "HLR"),
    ("GMT-SRS vs KARL",        "KARL"),
    ("GMT-SRS vs DKT/DRL-SRS", "DKT/DRL-SRS"),
    ("GMT-SRS vs DKVMN",       "DKVMN"),
]

# Comparisons: Full GMT-SRS vs ablation variants
ABLATION_COMPARISONS = [
    ("Full GMT-SRS vs No transfer",       "No transfer (λ=0)"),
    ("Full GMT-SRS vs Random attention",  "Random attention (λ=0.3)"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Run tests
# ─────────────────────────────────────────────────────────────────────────────

rows = []

print("\n=== Paired Wilcoxon Signed-Rank Tests (GMT-SRS vs Baselines) ===\n")
print(f"{'Comparison':<40}  {'Stat':>10}  {'p-value':>12}  {'Median diff':>12}")
print("-" * 80)

for label, method in BASELINE_COMPARISONS:
    baseline = _ep_array(method)
    stat, p  = wilcoxon(gmt, baseline, alternative="greater")
    med_diff = float(np.median(gmt - baseline))
    rows.append({"comparison": label, "statistic": stat, "p_value": p,
                 "median_diff": med_diff})
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"{label:<40}  {stat:>10.2f}  {p:>12.4e}  {med_diff:>+12.4f}  {sig}")

print()
print("=== Paired Wilcoxon Tests (Full GMT-SRS vs Ablation Variants) ===\n")
print(f"{'Comparison':<45}  {'Stat':>10}  {'p-value':>12}  {'Median diff':>12}")
print("-" * 85)

abl_full = _ep_array("Full GMT-SRS (λ=0.3, GAT)")

for label, method in ABLATION_COMPARISONS:
    ablation = _ep_array(method)
    stat, p  = wilcoxon(abl_full, ablation, alternative="greater")
    med_diff = float(np.median(abl_full - ablation))
    rows.append({"comparison": label, "statistic": stat, "p_value": p,
                 "median_diff": med_diff})
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"{label:<45}  {stat:>10.2f}  {p:>12.4e}  {med_diff:>+12.4f}  {sig}")

print()
print("Significance: *** p<0.001  ** p<0.01  * p<0.05  ns p≥0.05")
print("All tests one-sided (greater), paired by episode index.\n")

# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────

out_dir = _BACKEND / "results/final/tables"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "significance_results.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)
print(f"Saved → {out_path}")
