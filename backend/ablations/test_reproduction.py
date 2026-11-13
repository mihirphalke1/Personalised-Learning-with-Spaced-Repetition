"""
Phase-0 regression test: reproduce the paper's headline numbers from the current
code. Everything in the ablation program is downstream of these, so if this fails
the program stops.

Two tiers:

  fast (default)  Re-derive Spearman rho and the permutation p-value from the
                  per-method panel values in results/, using the same procedure
                  as scripts/run_phase1_gate.py. This does not trust the stored
                  rho; it recomputes the statistic from the raw panel numbers.
                  ~10 s.

  slow (opt-in)   Re-run the full panel pipeline end to end and assert the panel
                  values themselves.  Enable with ABLATION_SLOW=1.  ~25 min.

Headline targets (paper Table 1):
    F1  rho = -0.806   perm p = 0.00713
    F2  rho = -0.927   perm p = 0.00029
    F3  rho = -0.927   perm p = 0.00031
    fair-policy rho = -0.727   perm p = 0.01435
"""

from __future__ import annotations

import itertools
import math
import os
import subprocess
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from ablations.panel import load_arm

N_PERM = 200_000
PERM_SEED = 42

# (arm, expected rho, expected permutation p, correlation csv)
HEADLINE = [
    ("F1",          -0.8061, 0.00713, "phase1_gate_correlation_v6.csv"),
    ("F2",          -0.9273, 0.00029, "phase2b_correlation_v6.csv"),
    ("F3",          -0.9273, 0.00031, "phase2c_correlation_v6.csv"),
    ("fair_policy", -0.7273, 0.01435, "phase1_6_correlation_v6.csv"),
]


def _rho_from_ranks(r1: np.ndarray, r2: np.ndarray) -> float:
    """Identical to scripts/run_phase1_gate.py:_rho_from_ranks."""
    r1 = r1 - r1.mean(); r2 = r2 - r2.mean()
    denom = np.sqrt((r1 ** 2).sum() * (r2 ** 2).sum())
    return float((r1 * r2).sum() / denom) if denom > 0 else 0.0


def permutation_p(a: np.ndarray, s: np.ndarray, n_perm: int = N_PERM,
                  seed: int = PERM_SEED) -> tuple[float, float, str]:
    """Paper's procedure: shuffle the scheduling ranks against fixed prediction
    ranks; exact enumeration when n! <= n_perm, Monte-Carlo otherwise."""
    rho, _ = spearmanr(a, s)
    ar = pd.Series(a).rank().to_numpy()
    sr = pd.Series(s).rank().to_numpy()
    n = len(ar)
    rng = np.random.default_rng(seed)
    exact = math.factorial(n) <= n_perm
    if exact:
        null = np.array([_rho_from_ranks(ar, sr[list(p)])
                         for p in itertools.permutations(range(n))])
    else:
        null = np.array([_rho_from_ranks(ar, sr[rng.permutation(n)])
                         for _ in range(n_perm)])
    p = float(np.mean(np.abs(null) >= abs(rho) - 1e-12))
    return float(rho), p, "exact" if exact else f"MC({n_perm})"


@pytest.mark.parametrize("arm,exp_rho,exp_p,corr_csv", HEADLINE)
def test_headline_rho_recomputed_from_panel(arm, exp_rho, exp_p, corr_csv):
    """Recompute rho and p from the per-method values, not from the stored rho."""
    d = load_arm(arm)
    rho, p, kind = permutation_p(d["pred_auc"].to_numpy(), d["retention"].to_numpy())
    assert rho == pytest.approx(exp_rho, abs=5e-4), f"{arm}: rho {rho:+.4f}"
    # MC permutation p is stochastic; the seed is fixed so this is tight, but
    # allow a small tolerance in case numpy's generator changes.
    assert p == pytest.approx(exp_p, abs=1.5e-3), f"{arm}: perm p {p:.5f} ({kind})"


@pytest.mark.parametrize("arm,exp_rho,exp_p,corr_csv", HEADLINE)
def test_stored_correlation_csv_agrees(arm, exp_rho, exp_p, corr_csv):
    """The committed correlation artifact must match the recomputed statistic."""
    res = _BACKEND / "results"
    path = res / corr_csv
    if not path.exists():
        path = res / "archive" / "v6_intermediates" / corr_csv
    d = pd.read_csv(path)
    assert float(d["spearman_rho"].iloc[0]) == pytest.approx(exp_rho, abs=5e-4)
    assert float(d["p_permutation"].iloc[0]) == pytest.approx(exp_p, abs=1.5e-3)


def test_panel_sizes_match_paper():
    assert len(load_arm("F1")) == 10
    assert len(load_arm("F2")) == 10
    assert len(load_arm("F3")) == 10
    # the fair-policy arm carries DKT-Forget, so n = 11, not 10
    assert len(load_arm("fair_policy")) == 11


def test_fair_policy_is_the_conservative_headline():
    """The paper reports -0.73 as its headline because it is the weakest of the
    four. If that stops being true the abstract needs rewording."""
    rhos = {arm: spearmanr(load_arm(arm)["pred_auc"],
                           load_arm(arm)["retention"]).statistic
            for arm, *_ in HEADLINE}
    assert rhos["fair_policy"] == max(rhos.values()), rhos   # least negative


@pytest.mark.skipif(os.environ.get("ABLATION_SLOW") != "1",
                    reason="set ABLATION_SLOW=1 to re-run the full panel (~25 min)")
def test_full_pipeline_reproduces_panel_values():
    """Re-run the panel scripts and assert the per-method numbers, not just rho.

    Requires results/{gat_encoder.pt,dkt_sim.pt,dkvmn_sim.pt,simulated_learner.json,
    cognitive_load_estimator.json}; these live in results/archive/models_v1-4/ on a
    clean checkout and must be copied up first (see REPO_MAP.md §8).
    """
    for art in ("gat_encoder.pt", "dkt_sim.pt", "dkvmn_sim.pt",
                "simulated_learner.json", "cognitive_load_estimator.json"):
        assert (_BACKEND / "results" / art).exists(), (
            f"missing {art}; copy from results/archive/models_v1-4/")

    before = {arm: load_arm(arm).set_index("Method") for arm, *_ in HEADLINE[:3]}
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for script in ("run_phase1_gate.py",
                   "run_phase2b_independent_sim.py",
                   "run_phase2c_actr_sim.py"):
        r = subprocess.run([sys.executable, f"scripts/{script}"],
                           cwd=_BACKEND, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"{script} failed:\n{r.stderr[-2000:]}"

    for arm in ("F1", "F2", "F3"):
        after = load_arm(arm).set_index("Method")
        pd.testing.assert_series_equal(
            before[arm]["pred_auc"].sort_index(),
            after["pred_auc"].sort_index(), atol=1e-4, check_names=False)
        # F3 (ACT-R) carries a small stochastic wobble in absolute retention;
        # the paper's claim is about the ranking, so assert rank stability there.
        if arm == "F3":
            assert (before[arm]["retention"].rank().sort_index()
                    == after["retention"].rank().sort_index()).all()
        else:
            pd.testing.assert_series_equal(
                before[arm]["retention"].sort_index(),
                after["retention"].sort_index(), atol=1e-4, check_names=False)
