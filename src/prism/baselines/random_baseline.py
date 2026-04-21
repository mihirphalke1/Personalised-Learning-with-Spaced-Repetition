"""Uniform-random scheduler used as a floor in the evaluation harness."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


class RandomScheduler:
    name = "random"

    def __init__(self, concept_ids: List[int], seed: Optional[int] = None):
        self.concept_ids = [int(c) for c in concept_ids]
        self._rng = np.random.RandomState(seed if seed is not None else 0)
        self._n_reviews: Dict[int, int] = {cid: 0 for cid in self.concept_ids}
        self._last_seen: Dict[int, float] = {cid: 0.0 for cid in self.concept_ids}

    def select_action(self, current_time: float) -> int:
        return int(self._rng.choice(self.concept_ids))

    def update(self, concept_id: int, current_time: float, correct: float | bool) -> None:
        cid = int(concept_id)
        self._n_reviews[cid] = self._n_reviews.get(cid, 0) + 1
        self._last_seen[cid] = float(current_time)

    def predict_recall(self, concept_id: int, current_time: float) -> float:
        return 0.5

    def state_snapshot(self) -> Dict[int, dict]:
        return {
            cid: {"n_reviews": self._n_reviews.get(cid, 0), "last_seen": self._last_seen.get(cid, 0.0)}
            for cid in self.concept_ids
        }
