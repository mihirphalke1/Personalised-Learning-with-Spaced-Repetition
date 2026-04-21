"""Calibrate population-level memory parameters from Duolingo SLAM data."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


DEFAULT_BIN_EDGES: List[float] = [0.0, 1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 365.0]


@dataclass(frozen=True)
class CalibrationResult:
    s_population_mean: float
    s_population_std: float
    n_bins_used: int
    n_observations: int
    fit_success: bool
    bin_midpoints: List[float]
    bin_empirical_recall: List[float]
    bin_counts: List[int]


def _fit_exponential_decay(
    midpoints: np.ndarray,
    empirical: np.ndarray,
) -> tuple[float, float, bool]:
    """Fit ``P(t) = exp(-t / S)`` and return ``(S, S_std, success)``."""
    try:
        from scipy.optimize import curve_fit
    except Exception:
        return 7.0, 2.0, False

    def forgetting_curve(t: np.ndarray, s: float) -> np.ndarray:
        return np.exp(-t / max(1e-6, s))

    try:
        popt, pcov = curve_fit(
            forgetting_curve,
            midpoints,
            empirical,
            p0=[7.0],
            bounds=(0.1, 365.0),
        )
        s_pop = float(popt[0])
        s_std = float(np.sqrt(np.diag(pcov))[0])
        return s_pop, s_std, True
    except Exception:
        return 7.0, 2.0, False


def calibrate_memory_params(
    duolingo_parquet: str | Path = "data/processed/duolingo_clean.parquet",
    out_path: str | Path = "data/processed/memory_params.json",
    bin_edges: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Fit ``S_population`` on binned Duolingo deltas, write a JSON summary.

    Handles the case where the parquet is empty or missing — in that case we
    emit sensible population defaults so downstream modules still work.
    """
    bin_edges = bin_edges or DEFAULT_BIN_EDGES
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result: CalibrationResult
    duolingo_path = Path(duolingo_parquet)

    if duolingo_path.exists():
        df = pd.read_parquet(duolingo_path)
    else:
        df = pd.DataFrame(columns=["delta_t_days", "p_recall"])

    needed_cols = {"delta_t_days", "p_recall"}
    if not needed_cols.issubset(df.columns) or len(df) == 0:
        result = CalibrationResult(
            s_population_mean=7.0,
            s_population_std=2.0,
            n_bins_used=0,
            n_observations=0,
            fit_success=False,
            bin_midpoints=[],
            bin_empirical_recall=[],
            bin_counts=[],
        )
    else:
        df = df.copy()
        df["delta_t_days"] = pd.to_numeric(df["delta_t_days"], errors="coerce")
        df["p_recall"] = pd.to_numeric(df["p_recall"], errors="coerce")
        df = df[df["delta_t_days"].notna() & df["p_recall"].notna()]
        df = df[(df["delta_t_days"] > 0) & (df["delta_t_days"] <= bin_edges[-1])]

        if len(df) == 0:
            result = CalibrationResult(
                s_population_mean=7.0,
                s_population_std=2.0,
                n_bins_used=0,
                n_observations=0,
                fit_success=False,
                bin_midpoints=[],
                bin_empirical_recall=[],
                bin_counts=[],
            )
        else:
            df["bin"] = pd.cut(df["delta_t_days"], bins=bin_edges, include_lowest=True)
            grouped = df.groupby("bin", observed=True)["p_recall"].agg(["mean", "count"]).reset_index()
            grouped = grouped.dropna()

            midpoints: List[float] = []
            for interval in grouped["bin"]:
                if interval is None or pd.isna(interval):
                    midpoints.append(0.0)
                else:
                    midpoints.append(float((interval.left + interval.right) / 2.0))

            mids = np.asarray(midpoints, dtype=float)
            means = grouped["mean"].to_numpy(dtype=float)
            counts = grouped["count"].to_numpy(dtype=int)

            if len(mids) >= 2:
                s_pop, s_std, success = _fit_exponential_decay(mids, means)
            else:
                s_pop, s_std, success = 7.0, 2.0, False

            result = CalibrationResult(
                s_population_mean=round(float(s_pop), 4),
                s_population_std=round(float(s_std), 4),
                n_bins_used=int(len(mids)),
                n_observations=int(len(df)),
                fit_success=bool(success),
                bin_midpoints=[float(x) for x in mids],
                bin_empirical_recall=[float(x) for x in means],
                bin_counts=[int(x) for x in counts],
            )

    params = {
        "S_population_mean": result.s_population_mean,
        "S_population_std": result.s_population_std,
        "S_min": 0.1,
        "S_max": 365.0,
        "stability_decay_on_failure": 0.7,
        "stability_growth_factor": 0.1,
        "target_recall_threshold": 0.8,
        "fit_success": result.fit_success,
        "n_bins_used": result.n_bins_used,
        "n_observations": result.n_observations,
        "bin_midpoints": result.bin_midpoints,
        "bin_empirical_recall": result.bin_empirical_recall,
        "bin_counts": result.bin_counts,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    return params
