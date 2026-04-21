"""
Half-Life Regression (HLR) baseline.

Simplified per-concept half-life tracker inspired by the HLR paper
(Settles & Meeder, 2016). We adapt ``h_i`` online based on prediction error;
scheduling picks whichever concept has the smallest predicted recall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class _HLRState:
    log_half_life: float = 0.0  # ln(half-life in days), starting at 1 d
    last_review_time: float = 0.0
    n_reviews: int = 0


class HLRScheduler:
    name = "hlr"

    def __init__(
        self,
        concept_ids: List[int],
        learning_rate: float = 0.05,
        min_log_h: float = -2.0,
        max_log_h: float = 6.0,
    ):
        self.concept_ids = [int(c) for c in concept_ids]
        self._states: Dict[int, _HLRState] = {cid: _HLRState() for cid in self.concept_ids}
        self.lr = float(learning_rate)
        self.min_log_h = float(min_log_h)
        self.max_log_h = float(max_log_h)

    # ------------------------------------------------------------------
    def select_action(self, current_time: float) -> int:
        scored = [(cid, self.predict_recall(cid, current_time)) for cid in self._states.keys()]
        scored.sort(key=lambda x: x[1])
        return int(scored[0][0])

    def update(self, concept_id: int, current_time: float, correct: float | bool) -> None:
        cid = int(concept_id)
        if cid not in self._states:
            self._states[cid] = _HLRState()
        s = self._states[cid]
        correct_f = 1.0 if bool(correct) else 0.0

        p_pred = self.predict_recall(cid, current_time)
        # Move log_h toward higher values on success and lower on failure.
        direction = 1.0 if correct_f >= p_pred else -1.0
        magnitude = abs(correct_f - p_pred)
        s.log_half_life = float(
            min(self.max_log_h, max(self.min_log_h, s.log_half_life + self.lr * direction * magnitude * 4.0))
        )

        s.last_review_time = float(current_time)
        s.n_reviews += 1

    def predict_recall(self, concept_id: int, current_time: float) -> float:
        s = self._states.get(int(concept_id))
        if s is None or s.n_reviews == 0:
            return 0.5
        h = max(0.1, math.exp(s.log_half_life))
        delta = max(0.0, float(current_time) - s.last_review_time)
        return float(2.0 ** (-delta / h))

    def state_snapshot(self) -> Dict[int, dict]:
        return {cid: vars(st) for cid, st in self._states.items()}
