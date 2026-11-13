"""Unit tests for the Phase-0 seams. Run: venv/bin/python -m pytest ablations/test_seams.py -q"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import pytest

from ablations import metrics
from ablations.panel import FAMILY, all_arms, load_arm


# ── metric registry ──────────────────────────────────────────────────────────

def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < p).astype(int)
    return y, p


def test_registry_covers_direction_table():
    assert set(metrics.REGISTRY) == set(metrics.HIGHER_IS_BETTER)


def test_compute_all_one_pass_matches_individual():
    y, p = _toy()
    got = metrics.compute_all(y, p)
    assert got["auc"] == pytest.approx(metrics.auc(y, p))
    assert got["brier"] == pytest.approx(metrics.brier(y, p))
    assert got["log_loss"] == pytest.approx(metrics.log_loss_(y, p))


def test_perfect_predictions_score_perfectly():
    y = np.array([0, 0, 1, 1] * 500)
    p = np.where(y == 1, 0.999, 0.001)
    m = metrics.compute_all(y, p)
    assert m["auc"] == pytest.approx(1.0)
    assert m["brier"] < 1e-3
    assert m["ece_equal_width"] < 1e-2


def test_well_calibrated_generator_has_low_ece_and_unit_slope():
    y, p = _toy(n=60_000, seed=7)
    m = metrics.compute_all(y, p)
    assert m["ece_equal_width"] < 0.02
    assert m["ece_equal_mass"] < 0.02
    assert m["calibration_slope"] == pytest.approx(1.0, abs=0.08)


def test_overconfident_predictions_have_slope_below_one():
    y, p = _toy(n=40_000, seed=3)
    z = np.log(p / (1 - p))
    sharp = 1.0 / (1.0 + np.exp(-2.5 * z))           # too extreme
    assert metrics.calibration_slope(y, sharp) < 0.75


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.compute_all(np.array([0, 1]), np.array([0.5]))


def test_single_class_returns_nan_not_crash():
    y = np.zeros(50, dtype=int)
    p = np.linspace(0.1, 0.9, 50)
    assert np.isnan(metrics.auc(y, p))
    assert np.isnan(metrics.calibration_slope(y, p))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_recalibration_preserves_ranking_and_improves_calibration(method):
    y, p = _toy(n=20_000, seed=11)
    z = np.log(p / (1 - p))
    bad = 1.0 / (1.0 + np.exp(-(0.4 * z + 1.1)))     # mis-scaled and shifted
    fixed = metrics.recalibrate(y, bad, bad, method=method)
    # monotone map ⇒ AUC invariant (isotonic can tie values, so allow slack)
    assert metrics.auc(y, fixed) == pytest.approx(metrics.auc(y, bad), abs=2e-3)
    assert metrics.brier(y, fixed) < metrics.brier(y, bad)
    assert metrics.ece_equal_mass(y, fixed) < metrics.ece_equal_mass(y, bad)


# ── harness seam ─────────────────────────────────────────────────────────────

def test_harness_attaches_arrays_and_metrics():
    from src.baselines.leitner import LeitnerScheduler
    from src.evaluation.harness import EvaluationHarness

    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    sids = np.sort(df["student_id"].unique())[:60]
    small = df[df["student_id"].isin(sids)].copy()

    res = EvaluationHarness(LeitnerScheduler(), "Leitner").evaluate(
        small, warmup_frac=0.8, metric_registry=True)

    assert res.y_true is not None and res.r_pred is not None
    assert len(res.y_true) == res.n_test_interactions
    assert res.metrics is not None
    # the registry's AUC must equal the harness's own, from the same arrays
    assert res.metrics["auc"] == pytest.approx(res.auc_roc, abs=1e-12)


def test_harness_backward_compatible_without_registry():
    from src.baselines.sm2 import SM2Scheduler
    from src.evaluation.harness import EvaluationHarness

    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    sids = np.sort(df["student_id"].unique())[:40]
    small = df[df["student_id"].isin(sids)].copy()

    res = EvaluationHarness(SM2Scheduler(), "SM-2").evaluate(small, warmup_frac=0.8)
    assert res.metrics is None
    assert np.isfinite(res.auc_roc)


# ── panel / family seam ──────────────────────────────────────────────────────

def test_every_panel_method_has_a_family():
    for arm, d in all_arms().items():
        assert d["family"].notna().all(), arm


def test_family_split_sizes():
    f1 = load_arm("F1")
    assert len(f1) == 10
    assert (f1.family == "classical").sum() == 4
    assert (f1.family == "deep").sum() == 5
    assert (f1.family == "proposed").sum() == 1
    assert len(load_arm("fair_policy")) == 11


def test_pred_auc_identical_across_simulator_arms():
    """The prediction axis never touches the simulator, so F1/F2/F3 must agree."""
    arms = all_arms()
    base = arms["F1"].set_index("Method")["pred_auc"]
    for a in ("F2", "F3"):
        other = arms[a].set_index("Method")["pred_auc"]
        pd.testing.assert_series_equal(base.sort_index(), other.sort_index(),
                                       check_names=False)


def test_unknown_arm_raises():
    with pytest.raises(KeyError):
        load_arm("F9")
