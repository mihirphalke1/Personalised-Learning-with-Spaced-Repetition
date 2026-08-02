"""
FSRS baseline scheduler (Free Spaced Repetition Scheduler, DSR model).

FSRS is the modern spaced-repetition algorithm (default in Anki) built on the
three-component DSR model:

    Difficulty     D  ∈ [1, 10]   — item difficulty for this student
    Stability      S  (days)      — time for retrievability to fall to 0.9
    Retrievability R(t) ∈ [0, 1]  — power-law forgetting curve

    R(t) = (1 + FACTOR · t / S) ^ DECAY          DECAY = −0.5, FACTOR = 19/81
           (so R = 0.9 exactly at t = S)

The update rules (initial stability, difficulty drift, post-success stability
growth, post-lapse stability) follow the open-source FSRS-5 specification with
its published default weights `w` (19 parameters).  We use the default weights
rather than re-fitting so FSRS enters the panel as the community-standard model;
per-dataset fitting of `w` is Phase-0 work (see PAPER_PLAN.md §5-memory).

Grade mapping from (correct, rt_ms, concept median_rt):
    G = 1  Again  (incorrect)
    G = 2  Hard   (correct + slow,   rt > 1.5·median)
    G = 3  Good   (correct + normal)
    G = 4  Easy   (correct + fast,   rt < 0.75·median)

Harness / simulation interface
------------------------------
    .update(student_id, concept_label, correct, rt_ms, timestamp)
    .retrievability(student_id, concept_label, at_time)  → R(t)
The scheduler has no bespoke .select(); in the simulation it is driven by the
argmin-R fallback (review the concept with the lowest current retrievability),
which is FSRS's natural "review what is most overdue" policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

# ── FSRS-5 default weights (open-source FSRS project defaults) ────────────────
FSRS5_DEFAULT_W: tuple[float, ...] = (
    0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046,
    1.54575, 0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315,
    2.9898, 0.51655, 0.6621,
)

_DECAY  = -0.5
_FACTOR = 19.0 / 81.0          # = 0.9 ** (1/_DECAY) - 1, so R(S) = 0.9
_S_MIN  = 0.01
_S_MAX  = 36500.0
_D_MIN, _D_MAX = 1.0, 10.0


@dataclass(slots=True)
class FSRSState:
    stability:     float
    difficulty:    float
    last_reviewed: Optional[datetime]
    n_reviews:     int = 0


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class FSRSScheduler:
    """FSRS-5 scheduler with default weights.

    Parameters
    ----------
    median_rt_ms : dict[str, float], optional
        Per-concept median response time for the grade mapping.  Without it,
        every correct answer maps to G=3 (Good).
    w : tuple[float, ...]
        The 19 FSRS weights (defaults to FSRS5_DEFAULT_W).
    """

    def __init__(
        self,
        median_rt_ms: dict[str, float] | None = None,
        w:            tuple[float, ...] = FSRS5_DEFAULT_W,
    ) -> None:
        if len(w) < 19:
            raise ValueError(f"FSRS needs 19 weights, got {len(w)}")
        self.w = w
        self._median_rt: dict[str, float] = median_rt_ms or {}
        self._states: dict[tuple[int, str], FSRSState] = {}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_concept_stats(cls, concept_stats: dict) -> "FSRSScheduler":
        medians = {label: cs.median_rt_ms for label, cs in concept_stats.items()}
        return cls(median_rt_ms=medians)

    # ── State access ──────────────────────────────────────────────────────────

    def get_state(self, student_id: int, concept_label: str) -> FSRSState:
        key = (student_id, concept_label)
        if key not in self._states:
            self._states[key] = FSRSState(stability=self.w[2], difficulty=self.w[4],
                                          last_reviewed=None, n_reviews=0)
        return self._states[key]

    # ── FSRS core equations ────────────────────────────────────────────────────

    def _grade(self, correct: int, rt_ms: float, concept_label: str) -> int:
        if not correct:
            return 1
        median = self._median_rt.get(concept_label, 0.0)
        if median <= 0:
            return 3
        ratio = rt_ms / median
        if ratio < 0.75:
            return 4
        if ratio > 1.5:
            return 2
        return 3

    def _init_difficulty(self, g: int) -> float:
        d0 = self.w[4] - math.exp(self.w[5] * (g - 1)) + 1.0
        return _clip(d0, _D_MIN, _D_MAX)

    def _next_difficulty(self, d: float, g: int) -> float:
        delta = -self.w[6] * (g - 3)
        d_lin = d + delta * (10.0 - d) / 9.0        # linear damping
        d_rev = self.w[7] * self._init_difficulty(4) + (1.0 - self.w[7]) * d_lin
        return _clip(d_rev, _D_MIN, _D_MAX)

    def _stability_success(self, d: float, s: float, r: float, g: int) -> float:
        hard_penalty = self.w[15] if g == 2 else 1.0
        easy_bonus   = self.w[16] if g == 4 else 1.0
        alpha = (
            math.exp(self.w[8])
            * (11.0 - d)
            * (s ** -self.w[9])
            * (math.exp(self.w[10] * (1.0 - r)) - 1.0)
            * hard_penalty
            * easy_bonus
        )
        return _clip(s * (1.0 + alpha), _S_MIN, _S_MAX)

    def _stability_lapse(self, d: float, s: float, r: float) -> float:
        s_post = (
            self.w[11]
            * (d ** -self.w[12])
            * ((s + 1.0) ** self.w[13] - 1.0)
            * math.exp(self.w[14] * (1.0 - r))
        )
        return _clip(min(s_post, s), _S_MIN, _S_MAX)

    # ── Core API ──────────────────────────────────────────────────────────────

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp:     str | datetime,
    ) -> FSRSState:
        ts    = _parse_ts(timestamp)
        state = self.get_state(student_id, concept_label)
        g     = self._grade(correct, rt_ms, concept_label)

        if state.n_reviews == 0:
            s_new = _clip(self.w[g - 1], _S_MIN, _S_MAX)     # initial stability S0(G)
            d_new = self._init_difficulty(g)
        else:
            r = _retrievability(state.stability, state.last_reviewed, ts)
            d_new = self._next_difficulty(state.difficulty, g)
            if g == 1:
                s_new = self._stability_lapse(state.difficulty, state.stability, r)
            else:
                s_new = self._stability_success(state.difficulty, state.stability, r, g)

        new_state = FSRSState(stability=s_new, difficulty=d_new,
                              last_reviewed=ts, n_reviews=state.n_reviews + 1)
        self._states[(student_id, concept_label)] = new_state
        return new_state

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time:       str | datetime,
    ) -> float:
        at_time = _parse_ts(at_time)
        state   = self.get_state(student_id, concept_label)
        return _retrievability(state.stability, state.last_reviewed, at_time)


# ── Module-level helpers ──────────────────────────────────────────────────────

def _retrievability(s: float, last_reviewed: Optional[datetime], at_time: datetime) -> float:
    """FSRS power-law forgetting curve: R(t) = (1 + FACTOR·t/S)^DECAY."""
    if last_reviewed is None:
        return 0.0
    t = (at_time - last_reviewed).total_seconds() / 86_400.0
    if t <= 0.0:
        return 1.0
    return (1.0 + _FACTOR * t / max(s, _S_MIN)) ** _DECAY


def _parse_ts(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(ts))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
