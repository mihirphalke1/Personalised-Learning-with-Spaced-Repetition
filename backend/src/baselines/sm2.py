"""
SM-2 baseline scheduler (Wozniak 1987).

Tracks per-(student, concept_label) state:
  - interval   I  (days)    — scheduled gap to the next review
  - easiness   EF (≥1.3)    — difficulty modifier, starts at 2.5

Quality mapping from (correct, rt_ms, concept median_rt_ms):
  q = 5  correct + fast   (rt_ms < 0.75 * median)
  q = 4  correct + normal
  q = 3  correct + slow   (rt_ms > 1.5  * median)
  q = 1  incorrect

Retrievability approximation: treat the SM-2 interval as a half-life
    R = 2^(−Δ_days / I)

Public API
----------
    state  = SM2Scheduler.initial_state()
    state  = scheduler.update(student_id, concept_label, correct, rt_ms, timestamp)
    R      = scheduler.retrievability(student_id, concept_label, at_time)
    rec    = scheduler.recommend_next(student_id, concept_label)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

_LN2 = math.log(2.0)


@dataclass(slots=True)
class SM2State:
    interval:      float              # days until next review
    easiness:      float              # EF ≥ 1.3
    last_reviewed: Optional[datetime]
    n_reviews:     int = 0


class SM2Scheduler:
    """SM-2 scheduler.

    Parameters
    ----------
    median_rt_ms : dict[str, float], optional
        Per-concept median response time used for quality score mapping.
        If not provided, every correct answer maps to q=4.
    """

    EF_MIN     = 1.3
    EF_DEFAULT = 2.5
    I1         = 1.0    # first interval (days)
    I2         = 6.0    # second interval (days)

    def __init__(self, median_rt_ms: dict[str, float] | None = None) -> None:
        self._median_rt: dict[str, float] = median_rt_ms or {}
        self._states:    dict[tuple[int, str], SM2State] = {}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_concept_stats(cls, concept_stats: dict) -> "SM2Scheduler":
        """Build from a {label: ConceptStats} dict (MemoryModel format)."""
        medians = {label: cs.median_rt_ms for label, cs in concept_stats.items()}
        return cls(median_rt_ms=medians)

    # ── State access ──────────────────────────────────────────────────────────

    def get_state(self, student_id: int, concept_label: str) -> SM2State:
        key = (student_id, concept_label)
        if key not in self._states:
            self._states[key] = SM2State(
                interval=self.I1,
                easiness=self.EF_DEFAULT,
                last_reviewed=None,
            )
        return self._states[key]

    # ── Core API ──────────────────────────────────────────────────────────────

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp:     str | datetime,
    ) -> SM2State:
        ts    = _parse_ts(timestamp)
        state = self.get_state(student_id, concept_label)
        q     = self._quality(correct, rt_ms, concept_label)

        if q < 3:
            # Failed recall — reset interval, keep EF
            interval_new = self.I1
        else:
            n = state.n_reviews
            if n == 0:
                interval_new = self.I1
            elif n == 1:
                interval_new = self.I2
            else:
                interval_new = state.interval * state.easiness

        ef_new = state.easiness + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
        ef_new = max(self.EF_MIN, ef_new)

        new_state = SM2State(
            interval=interval_new,
            easiness=ef_new,
            last_reviewed=ts,
            n_reviews=state.n_reviews + 1,
        )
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
        if state.last_reviewed is None:
            return 0.0
        elapsed = (at_time - state.last_reviewed).total_seconds() / 86_400.0
        if elapsed <= 0.0:
            return 1.0
        interval = max(state.interval, 1e-6)
        return 2.0 ** (-elapsed / interval)

    def recommend_next(
        self, student_id: int, concept_label: str
    ) -> Optional[datetime]:
        """Return the recommended next review datetime, or None if unseen."""
        state = self.get_state(student_id, concept_label)
        if state.last_reviewed is None:
            return None
        return state.last_reviewed + timedelta(days=state.interval)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _quality(self, correct: int, rt_ms: float, concept_label: str) -> int:
        if not correct:
            return 1
        median = self._median_rt.get(concept_label, rt_ms)
        if median <= 0:
            return 4
        ratio = rt_ms / median
        if ratio < 0.75:
            return 5
        if ratio <= 1.5:
            return 4
        return 3


def _parse_ts(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(ts))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
