"""
Simplified FSRS (Free Spaced Repetition Scheduler) baseline.

This is a compact, deterministic variant of FSRS — it tracks per-concept
``stability`` and ``difficulty`` and selects the concept with the lowest
predicted recall at ``current_time``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class _FSRSState:
    stability: float = 1.0
    difficulty: float = 5.0
    last_review_time: float = 0.0
    n_reviews: int = 0


class FSRSScheduler:
    name = "fsrs"

    def __init__(
        self,
        concept_ids: List[int],
        requested_retention: float = 0.9,
        stability_growth: float = 1.3,
        stability_decay: float = 0.5,
        difficulty_rate: float = 0.1,
    ):
        self.concept_ids = [int(c) for c in concept_ids]
        self._states: Dict[int, _FSRSState] = {cid: _FSRSState() for cid in self.concept_ids}
        self.R = float(requested_retention)
        self.growth = float(stability_growth)
        self.decay = float(stability_decay)
        self.diff_rate = float(difficulty_rate)

    # ------------------------------------------------------------------
    def select_action(self, current_time: float) -> int:
        scored = [
            (cid, self.predict_recall(cid, current_time))
            for cid in self._states.keys()
        ]
        scored.sort(key=lambda x: x[1])
        return int(scored[0][0])

    def update(self, concept_id: int, current_time: float, correct: float | bool) -> None:
        cid = int(concept_id)
        if cid not in self._states:
            self._states[cid] = _FSRSState()
        s = self._states[cid]
        p_before = self.predict_recall(cid, current_time)
        correct_f = 1.0 if bool(correct) else 0.0

        if s.n_reviews == 0:
            s.stability = 1.0 + (1.0 - correct_f) * 0.5
        else:
            if correct_f > 0:
                growth = 1.0 + (self.growth - 1.0) * (1.0 - p_before) * (1.0 / max(1.0, s.difficulty / 5.0))
                s.stability = max(0.1, s.stability * growth)
            else:
                s.stability = max(0.1, s.stability * self.decay)

        diff_delta = -self.diff_rate if correct_f > 0 else self.diff_rate * 2.0
        s.difficulty = float(min(10.0, max(1.0, s.difficulty + diff_delta)))

        s.last_review_time = float(current_time)
        s.n_reviews += 1

    def predict_recall(self, concept_id: int, current_time: float) -> float:
        s = self._states.get(int(concept_id))
        if s is None or s.n_reviews == 0:
            return 0.5
        delta = max(0.0, float(current_time) - s.last_review_time)
        stab = max(0.1, float(s.stability))
        return float(math.exp(-delta / stab))

    def state_snapshot(self) -> Dict[int, dict]:
        return {cid: vars(st) for cid, st in self._states.items()}
