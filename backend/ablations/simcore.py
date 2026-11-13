"""
Shared simulator plumbing for the ablation program.

Additive: nothing here modifies `scripts/_sim_common.py` or the simulators. It
provides the three things the ablations need that the repo does not already
expose.

  make_learner_f1/f2/f3   uniform constructors for the three families
  generate_logs           run the published episode protocol with a reference
                          scheduler and RECORD the interactions, in the column
                          layout EvaluationHarness expects
  fit_level_slope         the empirical ground-truth slope of decision D1:
                          logit p = m_concept - c*log(1 + dt_days)
  InterpolatingScheduler  the one-parameter predictor family for Ablation A2

See ablations/PREREGISTRATION.md for the design decisions these encode.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts._sim_common import (
    MAX_STEPS, N_EPISODES, SEED_BASE, T0, WARMUP_N, load_artifacts,
    make_learner as _make_f1_learner,
)
from src.memory.memory_model import _parse_timestamp
from src.reinforcement_learning.actr_learner import ACTRLearner, ACTRParams
from src.reinforcement_learning.bkt_learner import BKTLearner, BKTParams

LEARNER_LAMBDA = 0.05          # matches run_phase1_gate.py
FAMILIES = ("F1", "F2", "F3")


# ── learner construction, one signature for all three families ───────────────

def make_family_learner(family: str, artifacts) -> object:
    """Build the simulator for `family` exactly as the published panel does."""
    df, concept_stats, all_labels, emb, l2i, _load_est = artifacts
    if family == "F1":
        return _make_f1_learner(df, learner_lambda=LEARNER_LAMBDA,
                                embeddings=emb, label_to_idx=l2i)
    medians = {l: cs.median_rt_ms for l, cs in concept_stats.items()}
    if family == "F2":
        lr = BKTLearner(all_labels, BKTParams(), concept_median_rt_ms=medians)
        lr.attach_transfer_graph(emb, l2i)
        return lr
    if family == "F3":
        lr = ACTRLearner(all_labels, ACTRParams(), concept_median_rt_ms=medians)
        lr.attach_transfer_graph(emb, l2i)
        return lr
    raise KeyError(f"unknown family {family!r}; expected one of {FAMILIES}")


# ── log generation ───────────────────────────────────────────────────────────

def generate_logs(
    sched,
    learner,
    all_labels: list[str],
    n_episodes: int = N_EPISODES,
    seed_base:  int = SEED_BASE,
    sched_seed: int = 1,
    max_steps:  int = MAX_STEPS,
) -> pd.DataFrame:
    """Run the published episode protocol and record every interaction.

    Mirrors `scripts/_sim_common.run_sim` step for step (same warmup, same daily
    tick, same seeding discipline) but returns the interaction log instead of a
    retention summary. Columns are the ones EvaluationHarness consumes, plus
    `gap_days` (elapsed since the previous review of that student x concept,
    NaN on first exposure).
    """
    has_select = hasattr(sched, "select") and callable(sched.select)
    rows: list[dict] = []

    for ep in range(n_episodes):
        student_id = sched_seed * 10_000 + ep
        ep_rng = np.random.default_rng(seed_base + ep)
        learner.rng = np.random.default_rng(seed_base + ep + 100_000)
        learner.reset(student_id=student_id)
        seen: list[str] = []
        last_seen: dict[str, object] = {}

        def _record(label, resp, ts):
            prev = last_seen.get(label)
            gap = np.nan if prev is None else (ts - prev).total_seconds() / 86_400.0
            rows.append({
                "student_id": student_id, "concept_label": label,
                "timestamp": ts, "correct": int(resp.correct),
                "response_time_ms": float(resp.rt_ms), "gap_days": gap,
            })
            last_seen[label] = ts

        for i, label in enumerate(
            ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        ):
            t = T0 + timedelta(days=-(WARMUP_N - i))
            resp = learner.respond(label, t)
            sched.update(student_id, label, resp.correct, resp.rt_ms, t)
            _record(label, resp, t)
            seen.append(label)

        current_time = T0
        for _step in range(max_steps):
            if has_select:
                concept, _ = sched.select(student_id, seen, current_time)
            else:
                rs = {l: sched.retrievability(student_id, l, current_time) for l in seen}
                concept = min(rs, key=rs.get)
            resp = learner.respond(concept, current_time)
            sched.update(student_id, concept, resp.correct, resp.rt_ms, current_time)
            _record(concept, resp, current_time)
            current_time += timedelta(days=1)

    out = pd.DataFrame(rows)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out


# ── D1: the empirical ground-truth slope ─────────────────────────────────────

@dataclass
class LevelSlopeFit:
    c_true:   float               # fitted forgetting slope on log(1+dt)
    level:    dict[str, float]    # per-concept level m_concept (logit units)
    level_default: float          # fallback for an unseen concept
    n_rows:   int
    base_rate: float

    def as_dict(self) -> dict:
        return {"c_true": self.c_true, "level_default": self.level_default,
                "n_rows": self.n_rows, "base_rate": self.base_rate,
                "n_concepts": len(self.level)}


def fit_level_slope(logs: pd.DataFrame, min_rows_per_concept: int = 5) -> LevelSlopeFit:
    """Fit  logit p = m_concept - c * log(1 + dt_days)  by maximum likelihood.

    Decision D1 of the pre-registration: this defines `c_true` for a simulator
    family, on the same scale for all three, and supplies the level estimate that
    Ablation A2 holds fixed while sweeping the believed slope.

    Only rows with a prior exposure (finite gap) are used, because the level of a
    never-seen concept is not identified from a forgetting model.
    """
    d = logs[np.isfinite(logs["gap_days"])].copy()
    if d.empty:
        raise ValueError("no repeat exposures in logs; cannot fit a forgetting slope")
    keep = d["concept_label"].value_counts()
    keep = set(keep[keep >= min_rows_per_concept].index)
    d = d[d["concept_label"].isin(keep)]

    g = np.log1p(d["gap_days"].to_numpy(dtype=float))
    labels = sorted(d["concept_label"].unique())
    idx = {l: i for i, l in enumerate(labels)}
    X = np.zeros((len(d), len(labels) + 1), dtype=float)
    X[np.arange(len(d)), d["concept_label"].map(idx).to_numpy()] = 1.0
    X[:, -1] = g
    y = d["correct"].to_numpy(dtype=int)

    # no intercept: the per-concept dummies ARE the intercepts (the level)
    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=5000,
                            fit_intercept=False).fit(X, y)
    coef = lr.coef_[0]
    level = {l: float(coef[idx[l]]) for l in labels}
    c_true = float(-coef[-1])          # model is  m - c*g, sklearn fits  +beta*g
    return LevelSlopeFit(c_true=c_true, level=level,
                         level_default=float(np.mean(list(level.values()))),
                         n_rows=int(len(d)), base_rate=float(y.mean()))


# ── A2: the one-parameter predictor family ───────────────────────────────────

class InterpolatingScheduler:
    """logit R(t) = m_concept - c_hat * log(1 + dt_days).

    c_hat = 0        level-only: a pure who/what predictor, blind to elapsed time
    c_hat = c_true   slope-correct
    c_hat > c_true   over-steep

    Implements the scheduler protocol (`update` / `retrievability`) so it drops
    into both EvaluationHarness and run_sim unchanged. It has no `select`, so
    run_sim drives it with the argmin-R fallback, which is the published protocol
    for every non-GMT method in the panel.
    """

    def __init__(self, level: dict[str, float], c_hat: float,
                 level_default: float = 0.0):
        self.level = dict(level)
        self.c_hat = float(c_hat)
        self.level_default = float(level_default)
        self._last: dict[tuple[int, str], object] = {}

    def update(self, student_id, concept_label, correct, rt_ms, timestamp):
        self._last[(student_id, concept_label)] = _parse_timestamp(timestamp)

    def retrievability(self, student_id, concept_label, at_time) -> float:
        at_time = _parse_timestamp(at_time)
        m = self.level.get(concept_label, self.level_default)
        last = self._last.get((student_id, concept_label))
        if last is None:
            gap = 0.0                      # unseen: no elapsed time to penalise
        else:
            gap = max((at_time - last).total_seconds() / 86_400.0, 0.0)
        z = m - self.c_hat * np.log1p(gap)
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))


__all__ = ["FAMILIES", "make_family_learner", "generate_logs", "fit_level_slope",
           "LevelSlopeFit", "InterpolatingScheduler", "load_artifacts"]


# ── Ablation B: interval-choosing episode protocol (decision D2) ─────────────
#
# The published runner advances exactly one day per step and the scheduler picks
# WHICH item to review.  Injected interval jitter has nothing to act on there, so
# B needs a protocol where the scheduler chooses WHEN.
#
# Every method in the panel exposes `retrievability(student, concept, at_time)`,
# so all of them can drive a threshold policy: pick the gap at which the method's
# own predicted recall falls to r*.  That is exactly the threshold scheduler of
# the paper's Proposition 1, and it works uniformly for time-blind models too —
# they simply return the same gap every time, which is the point.

HORIZON_DAYS = 60.0
MAX_REVIEWS  = 40
R_STAR       = 0.90
MIN_GAP_DAYS = 0.25
MAX_GAP_DAYS = 365.0


def threshold_interval(sched, student_id: int, concept: str, now,
                       r_star: float = R_STAR,
                       lo: float = MIN_GAP_DAYS, hi: float = MAX_GAP_DAYS) -> float:
    """Gap at which `sched`'s predicted recall for this card falls to r_star.

    Bisection on a monotone-decreasing R̂(t).  If R̂ never drops to r_star inside
    [lo, hi] the corresponding bound is returned, which is how a time-blind model
    ends up with a constant interval.
    """
    def r_at(days: float) -> float:
        return float(sched.retrievability(student_id, concept,
                                          now + timedelta(days=float(days))))
    if r_at(lo) <= r_star:
        return lo
    if r_at(hi) >= r_star:
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if r_at(mid) > r_star:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_episode_interval(
    sched, learner, all_labels: list[str], *,
    jitter_sigma: float = 0.0,
    interval_pool: np.ndarray | None = None,
    n_episodes: int = 20,
    seed_base: int = SEED_BASE,
    sched_seed: int = 1,
    horizon_days: float = HORIZON_DAYS,
    max_reviews: int = MAX_REVIEWS,
) -> tuple[pd.DataFrame, float]:
    """Threshold-scheduling episodes with a controlled amount of interval noise.

    jitter_sigma : multiplicative log-normal perturbation, interval *= exp(N(0, s)).
    interval_pool: if given, the interval is drawn from this pool INDEPENDENT of
                   card state instead of being chosen by the scheduler.  This is
                   the fully-random upper bound: it preserves the marginal
                   interval distribution and destroys its dependence on state.

    Both the review log and the mean final retention (at a FIXED horizon, so
    methods that space differently are still compared at the same moment) are
    returned.
    """
    rows: list[dict] = []
    retentions: list[float] = []

    for ep in range(n_episodes):
        student_id = sched_seed * 10_000 + ep
        ep_rng = np.random.default_rng(seed_base + ep)
        jit_rng = np.random.default_rng(seed_base + ep + 500_000)
        learner.reset(student_id=student_id)
        learner.rng = np.random.default_rng(seed_base + ep + 100_000)

        pool = ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        last_seen: dict[str, object] = {}
        due: dict[str, float] = {}

        def _record(label, resp, ts):
            prev = last_seen.get(label)
            gap = np.nan if prev is None else (ts - prev).total_seconds() / 86_400.0
            rows.append({"student_id": student_id, "concept_label": label,
                         "timestamp": ts, "correct": int(resp.correct),
                         "response_time_ms": float(resp.rt_ms), "gap_days": gap})
            last_seen[label] = ts

        # warmup: one exposure each, on the days before T0
        for i, label in enumerate(pool):
            t = T0 + timedelta(days=-(WARMUP_N - i))
            resp = learner.respond(label, t)
            sched.update(student_id, label, resp.correct, resp.rt_ms, t)
            _record(label, resp, t)
            due[label] = 0.0

        # due-queue: always review whatever is due soonest
        for label in pool:
            iv = (float(jit_rng.choice(interval_pool)) if interval_pool is not None
                  else threshold_interval(sched, student_id, label, T0))
            if jitter_sigma > 0:
                iv *= float(np.exp(jit_rng.normal(0.0, jitter_sigma)))
            due[label] = float(np.clip(iv, MIN_GAP_DAYS, MAX_GAP_DAYS))

        for _ in range(max_reviews):
            label = min(due, key=due.get)
            t_days = due[label]
            if t_days > horizon_days:
                break
            ts = T0 + timedelta(days=t_days)
            resp = learner.respond(label, ts)
            sched.update(student_id, label, resp.correct, resp.rt_ms, ts)
            _record(label, resp, ts)
            iv = (float(jit_rng.choice(interval_pool)) if interval_pool is not None
                  else threshold_interval(sched, student_id, label, ts))
            if jitter_sigma > 0:
                iv *= float(np.exp(jit_rng.normal(0.0, jitter_sigma)))
            due[label] = t_days + float(np.clip(iv, MIN_GAP_DAYS, MAX_GAP_DAYS))

        end = T0 + timedelta(days=horizon_days)
        retentions.append(float(np.mean([learner.retrievability(l, end) for l in pool])))

    out = pd.DataFrame(rows)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out, float(np.mean(retentions))


# ── card-state features + FWL scheduling competence, in-simulator ────────────

STATE_FEATS = ["review_index", "past_recall_rate", "cum_prior_lapses", "log_prev_interval"]


def add_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """History-only, method-agnostic card state — the simulator analogue of
    `scripts/run_anki_ope.py:add_state_features`."""
    d = df.sort_values(["student_id", "concept_label", "timestamp"]).reset_index(drop=True)
    gc = d.groupby(["student_id", "concept_label"], sort=False)
    past_n = gc.cumcount()
    past_correct = gc["correct"].cumsum() - d["correct"]
    gmean = float(d["correct"].mean())
    d["review_index"] = past_n.astype(float)
    d["past_recall_rate"] = (past_correct / past_n.replace(0, np.nan)).fillna(gmean)
    d["cum_prior_lapses"] = (past_n - past_correct).astype(float)
    d["log_prev_interval"] = np.log1p(gc["gap_days"].shift(1).fillna(0.0).clip(lower=0))
    d["log_delta_t"] = np.log1p(d["gap_days"].fillna(0.0).clip(lower=0))
    d["is_eval"] = (d["review_index"] >= 1).astype(int)
    return d


def residual_gap_variance(d: pd.DataFrame) -> float:
    """Realized Var(g(t) | s): the variance in log-gap that card state does NOT
    explain. This is the quantity Proposition 2 names, so it is the honest x-axis
    for the jitter sweep."""
    from sklearn.linear_model import LinearRegression
    e = d[d["is_eval"] == 1]
    if len(e) < 50:
        return float("nan")
    X = e[STATE_FEATS].to_numpy()
    g = e["log_delta_t"].to_numpy()
    resid = g - LinearRegression().fit(X, g).predict(X)
    return float(np.var(resid))


__all__ += ["HORIZON_DAYS", "MAX_REVIEWS", "R_STAR", "MIN_GAP_DAYS", "MAX_GAP_DAYS",
            "threshold_interval", "run_episode_interval", "STATE_FEATS",
            "add_state_features", "residual_gap_variance"]
