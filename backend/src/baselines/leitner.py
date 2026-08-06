"""
Leitner box-system scheduler.

The classic pre-computational spaced-repetition system: each (student, concept)
sits in a numbered box.  A correct answer promotes it one box (longer interval);
an incorrect answer demotes it to box 0 (review soon).  Box b has review
interval `base_interval · ratio^b` days.

    interval(b) = base_interval · ratio ** b
    R(t)        = 2 ** (−t / interval(b))          half-life = interval of current box

Leitner is a genuine scheduler but a coarse recall *predictor* (retrievability is
a step function of the box level), which is exactly why it belongs in the panel:
a decent scheduler that is a weak predictor.

Harness / simulation interface
------------------------------
    .update(student_id, concept_label, correct, rt_ms, timestamp)
    .retrievability(student_id, concept_label, at_time)
No bespoke .select(); driven by the argmin-R fallback in the simulation (review
the lowest-retrievability concept — i.e. the one most overdue for its box).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


@dataclass(slots=True)
class LeitnerState:
    box:           int
    last_reviewed: Optional[datetime]
    n_reviews:     int = 0


class LeitnerScheduler:
    """Leitner box scheduler.

    Parameters
    ----------
    n_boxes : int
        Number of boxes (box index saturates at n_boxes − 1).
    base_interval : float
        Interval (days) of box 0.
    ratio : float
        Multiplicative interval growth per box.
    """

    def __init__(
        self,
        n_boxes:       int   = 6,
        base_interval: float = 1.0,
        ratio:         float = 2.0,
    ) -> None:
        self.n_boxes       = n_boxes
        self.base_interval = base_interval
        self.ratio         = ratio
        self._states: dict[tuple[int, str], LeitnerState] = {}

    def _interval(self, box: int) -> float:
        return self.base_interval * (self.ratio ** box)

    def get_state(self, student_id: int, concept_label: str) -> LeitnerState:
        key = (student_id, concept_label)
        if key not in self._states:
            self._states[key] = LeitnerState(box=0, last_reviewed=None)
        return self._states[key]

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp:     str | datetime,
    ) -> LeitnerState:
        ts    = _parse_ts(timestamp)
        state = self.get_state(student_id, concept_label)
        if correct:
            box_new = min(state.box + 1, self.n_boxes - 1)
        else:
            box_new = 0
        new_state = LeitnerState(box=box_new, last_reviewed=ts,
                                 n_reviews=state.n_reviews + 1)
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
        t = (at_time - state.last_reviewed).total_seconds() / 86_400.0
        if t <= 0.0:
            return 1.0
        return 2.0 ** (-t / self._interval(state.box))


def _parse_ts(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(ts))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
