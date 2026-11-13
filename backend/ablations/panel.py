"""
Canonical method panel with `family` labels.

Seam for Ablation A: the paper's panel is defined inline in
`scripts/run_phase1_gate.py` as (name, group) pairs whose `group` mixes four
incomparable things ("Classical", "SRS", "Deep", "Deep/Retrieval", "Proposed").
Ablation A needs a clean binary `classical` / `deep` split, plus the ability to
drop the proposed method.

This module adds the label without touching the panel construction: `FAMILY` maps
the exact method names used in the published CSVs, and the helpers read the panel
straight out of those CSVs so there is no second source of truth for the numbers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_BACKEND = Path(__file__).resolve().parent.parent
RESULTS = _BACKEND / "results"

# `classical` = fits or assumes an explicit forgetting curve over elapsed time.
# `deep`      = neural sequence model over the interaction stream.
# GMT-SRS is the paper's own proposal and is deliberately NOT in either bucket;
# Ablation A drops it or reports it separately.
FAMILY: dict[str, str] = {
    "SM-2":        "classical",
    "Leitner":     "classical",
    "HLR":         "classical",
    "FSRS":        "classical",
    "KARL":        "deep",
    "DKT/DRL-SRS": "deep",
    "DKVMN":       "deep",
    "SAKT":        "deep",
    "AKT":         "deep",
    "DKT-Forget":  "deep",
    "GMT-SRS":     "proposed",
}

# (csv, retention column) per evaluation arm.
ARMS: dict[str, tuple[str, str]] = {
    "F1":          ("phase1_gate_panel_v6.csv",        "Sched_Retention"),
    "F2":          ("phase2b_independent_sim_v6.csv",  "BKT_Sched_Retention"),
    "F3":          ("phase2c_actr_sim_v6.csv",         "ACTR_Sched_Retention"),
    "fair_policy": ("phase1_6_panel_v6.csv",           "Sched_Retention"),
}


def load_arm(arm: str, results_dir: Path = RESULTS) -> pd.DataFrame:
    """Panel for one evaluation arm, with a `family` column attached.

    Returns columns: Method, family, pred_auc, retention.
    """
    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    csv, ycol = ARMS[arm]
    path = results_dir / csv
    if not path.exists():
        alt = results_dir / "archive" / "v6_intermediates" / csv
        if not alt.exists():
            raise FileNotFoundError(f"{csv} not found in {results_dir} or archive/v6_intermediates")
        path = alt
    d = pd.read_csv(path)
    missing = set(d["Method"]) - set(FAMILY)
    if missing:
        raise KeyError(f"methods with no family label: {sorted(missing)}")
    return pd.DataFrame({
        "Method":    d["Method"],
        "family":    d["Method"].map(FAMILY),
        "pred_auc":  d["Pred_AUC"].astype(float),
        "retention": d[ycol].astype(float),
    })


def all_arms(results_dir: Path = RESULTS) -> dict[str, pd.DataFrame]:
    return {arm: load_arm(arm, results_dir) for arm in ARMS}
