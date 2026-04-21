from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prism.memory.calibrate import calibrate_memory_params


def _make_synthetic_slam(tmp_path: Path, s_true: float = 5.0, n_per_bin: int = 200) -> Path:
    rng = np.random.default_rng(0)
    delta_ts = rng.uniform(0.5, 60.0, size=n_per_bin * 6)
    p_true = np.exp(-delta_ts / s_true)
    # Bernoulli-sample recall for realism.
    recall = (rng.uniform(0, 1, size=delta_ts.shape) < p_true).astype(float)
    df = pd.DataFrame({"delta_t_days": delta_ts, "p_recall": recall})
    out = tmp_path / "duolingo_clean.parquet"
    df.to_parquet(out, index=False)
    return out


def test_calibrate_recovers_approximate_population_s(tmp_path: Path):
    duolingo = _make_synthetic_slam(tmp_path, s_true=5.0)
    out_path = tmp_path / "memory_params.json"
    params = calibrate_memory_params(duolingo_parquet=duolingo, out_path=out_path)
    assert out_path.exists()
    reloaded = json.loads(out_path.read_text())
    assert reloaded["S_population_mean"] == params["S_population_mean"]
    assert params["fit_success"] is True
    # Fit should be within a reasonable envelope of the true S.
    assert 2.0 <= params["S_population_mean"] <= 10.0
    assert params["n_observations"] > 0


def test_calibrate_falls_back_when_parquet_missing(tmp_path: Path):
    missing = tmp_path / "does_not_exist.parquet"
    out_path = tmp_path / "memory_params.json"
    params = calibrate_memory_params(duolingo_parquet=missing, out_path=out_path)
    assert out_path.exists()
    assert params["S_population_mean"] == pytest.approx(7.0)
    assert params["fit_success"] is False
    assert params["n_observations"] == 0
