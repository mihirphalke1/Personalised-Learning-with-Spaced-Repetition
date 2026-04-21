"""
SM-2 spaced repetition scheduler.

Implements the classic SuperMemo 2 algorithm. For a continuous ``correct``
signal in ``[0, 1]`` we map to a quality grade in ``{0..5}`` as
``q = round(correct * 5)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class _SM2State:
    ef: float = 2.5
    n_reviews: int = 0
    interval_days: float = 0.0
    last_review_time: float = 0.0
    due_time: float = 0.0


class SM2Scheduler:
    """SM-2 scheduler implementing the PRISM baseline contract."""

    name = "sm2"

    def __init__(self, concept_ids: List[int]):
        self.concept_ids = [int(c) for c in concept_ids]
        self._states: Dict[int, _SM2State] = {cid: _SM2State() for cid in self.concept_ids}

    # ------------------------------------------------------------------
    # PRISM baseline contract
    # ------------------------------------------------------------------

    def select_action(self, current_time: float) -> int:
        """Pick the most overdue concept. If none are due, return the earliest one."""
        due = [
            (cid, state.due_time)
            for cid, state in self._states.items()
            if state.due_time <= current_time
        ]
        if due:
            due.sort(key=lambda x: x[1])
            return int(due[0][0])
        soonest = min(self._states.items(), key=lambda kv: kv[1].due_time)
        return int(soonest[0])

    def update(self, concept_id: int, current_time: float, correct: float | bool) -> None:
        cid = int(concept_id)
        if cid not in self._states:
            self._states[cid] = _SM2State()
        state = self._states[cid]

        q = int(round(float(correct) * 5))
        q = max(0, min(5, q))

        if q < 3:
            state.n_reviews = 0
            state.interval_days = 1.0
        else:
            if state.n_reviews == 0:
                state.interval_days = 1.0
            elif state.n_reviews == 1:
                state.interval_days = 6.0
            else:
                state.interval_days = state.interval_days * state.ef
            state.ef = max(
                1.3,
                state.ef + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)),
            )
            state.n_reviews += 1

        state.last_review_time = float(current_time)
        state.due_time = float(current_time) + float(state.interval_days)

    def predict_recall(self, concept_id: int, current_time: float) -> float:
        """Approximate ``P(recall)`` using ``max(0, 1 - overdue / interval)``."""
        state = self._states.get(int(concept_id))
        if state is None or state.n_reviews == 0:
            return 0.5
        overdue = max(0.0, float(current_time) - state.last_review_time)
        if state.interval_days <= 0:
            return 0.5
        return float(max(0.0, min(1.0, 1.0 - overdue / (state.interval_days * 1.5))))

    def state_snapshot(self) -> Dict[int, dict]:
        return {cid: vars(s) for cid, s in self._states.items()}
