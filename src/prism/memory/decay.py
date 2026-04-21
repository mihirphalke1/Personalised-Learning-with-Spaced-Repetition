"""
Per-concept Ebbinghaus / ACT-R memory decay model.

Each concept tracked by a learner has its own ``(stability S_i, difficulty D_i)``
pair. The recall probability at time ``t`` since last review is
``P(t) = exp(-t / S_i)``. Stability grows on successful recall and decays on
failure.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


S_MIN_DEFAULT = 0.1
S_MAX_DEFAULT = 365.0
STABILITY_GROWTH_FACTOR = 0.1
STABILITY_DECAY_ON_FAILURE = 0.7
DEFAULT_TARGET_RECALL = 0.8


@dataclass
class ConceptMemoryState:
    """Memory state for one concept for one learner.

    ``stability`` is in days. ``last_review_time`` is also expressed in days
    since an arbitrary epoch chosen by the caller (typically profile creation).
    """

    concept_id: int
    stability: float
    difficulty: float
    last_review_time: float = 0.0
    n_reviews: int = 0
    n_correct: int = 0
    s_min: float = S_MIN_DEFAULT
    s_max: float = S_MAX_DEFAULT

    def recall_probability(self, current_time: float) -> float:
        """Return ``exp(-delta_t / S)`` clamped to ``(eps, 1-eps)``."""
        delta_t = max(0.0, current_time - self.last_review_time)
        stability = max(self.s_min, float(self.stability))
        p = math.exp(-delta_t / stability)
        return float(np.clip(p, 1e-6, 1.0 - 1e-6))

    def days_until_target_recall(self, target: float = DEFAULT_TARGET_RECALL) -> float:
        """Days from last review until ``P(recall)`` drops below ``target``."""
        if target <= 0.0 or target >= 1.0:
            return 0.0
        return max(0.0, -float(self.stability) * math.log(target))

    def update(self, current_time: float, correct: bool) -> None:
        """Update stability in-place after a review event at ``current_time``."""
        p_at_review = self.recall_probability(current_time)
        self.n_reviews += 1
        if correct:
            self.n_correct += 1
            growth = 1.0 + STABILITY_GROWTH_FACTOR * (1.0 - p_at_review)
            self.stability = float(np.clip(self.stability * growth, self.s_min, self.s_max))
        else:
            self.stability = float(
                np.clip(self.stability * STABILITY_DECAY_ON_FAILURE, self.s_min, self.s_max)
            )
        self.last_review_time = float(current_time)

    def is_due(self, current_time: float, threshold: float = DEFAULT_TARGET_RECALL) -> bool:
        return self.recall_probability(current_time) < threshold

    def urgency(self, current_time: float) -> float:
        """Higher ``urgency`` = more overdue. Returns ``1 - P(recall)``."""
        return float(1.0 - self.recall_probability(current_time))

    def to_dict(self) -> dict:
        return {
            "concept_id": int(self.concept_id),
            "stability": float(self.stability),
            "difficulty": float(self.difficulty),
            "last_review_time": float(self.last_review_time),
            "n_reviews": int(self.n_reviews),
            "n_correct": int(self.n_correct),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConceptMemoryState":
        allowed = {k for k in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in allowed})


class LearnerMemoryProfile:
    """Complete memory state for all concepts for one learner."""

    def __init__(
        self,
        concept_stability_init: Dict[int, float],
        concept_difficulty: Dict[int, float],
        learner_id: str = "default",
        creation_time: float = 0.0,
    ) -> None:
        self.learner_id = learner_id
        self._stability_init = {int(k): float(v) for k, v in concept_stability_init.items()}
        self._difficulty = {int(k): float(v) for k, v in concept_difficulty.items()}
        self._states: Dict[int, ConceptMemoryState] = {}
        self.session_count: int = 0
        self.total_reviews: int = 0
        self.creation_time: float = float(creation_time)

    def _get_or_create(self, concept_id: int) -> ConceptMemoryState:
        cid = int(concept_id)
        if cid not in self._states:
            self._states[cid] = ConceptMemoryState(
                concept_id=cid,
                stability=self._stability_init.get(cid, 7.0),
                difficulty=self._difficulty.get(cid, 0.5),
                last_review_time=self.creation_time,
            )
        return self._states[cid]

    @property
    def known_concept_ids(self) -> List[int]:
        return sorted(self._stability_init.keys())

    @property
    def states(self) -> Dict[int, ConceptMemoryState]:
        return self._states

    def get_state(self, concept_id: int) -> ConceptMemoryState:
        return self._get_or_create(concept_id)

    def update(self, concept_id: int, current_time: float, correct: bool) -> None:
        state = self._get_or_create(concept_id)
        state.update(current_time, correct)
        self.total_reviews += 1

    def get_due_concepts(
        self,
        current_time: float,
        threshold: float = DEFAULT_TARGET_RECALL,
        max_n: int = 50,
    ) -> List[int]:
        due = [
            (cid, s.urgency(current_time))
            for cid, s in self._states.items()
            if s.is_due(current_time, threshold)
        ]
        due.sort(key=lambda x: -x[1])
        return [cid for cid, _ in due[:max_n]]

    def get_memory_vector(
        self,
        concept_ids: List[int],
        current_time: float,
    ) -> np.ndarray:
        """Return a ``[N, 4]`` matrix of
        ``[P_recall, days_since_review_norm, stability_norm, n_reviews_log]``.

        All values are in ``[0, 1]`` (``days_since`` capped at 60 d,
        ``stability`` capped at 30 d, ``n_reviews`` capped at log1p(100)).
        """
        rows = np.zeros((len(concept_ids), 4), dtype=np.float32)
        log_norm = math.log1p(100.0)
        for i, cid in enumerate(concept_ids):
            s = self._get_or_create(cid)
            p = s.recall_probability(current_time)
            days_since = min(60.0, max(0.0, current_time - s.last_review_time)) / 60.0
            stab_norm = min(1.0, s.stability / 30.0)
            n_rev_log = math.log1p(s.n_reviews) / log_norm
            rows[i] = (p, days_since, stab_norm, n_rev_log)
        return rows

    def get_top_at_risk(self, current_time: float, k: int = 5) -> List[int]:
        """Top-``k`` concepts by urgency among those the learner has seen."""
        if not self._states:
            return []
        scored = [(cid, s.urgency(current_time)) for cid, s in self._states.items()]
        scored.sort(key=lambda x: -x[1])
        return [cid for cid, _ in scored[:k]]

    # -- persistence ---------------------------------------------------------

    def serialize(self) -> dict:
        return {
            "learner_id": self.learner_id,
            "session_count": self.session_count,
            "total_reviews": self.total_reviews,
            "creation_time": self.creation_time,
            "stability_init": self._stability_init,
            "difficulty": self._difficulty,
            "states": {str(cid): s.to_dict() for cid, s in self._states.items()},
        }

    def deserialize(self, d: dict) -> None:
        self.learner_id = d.get("learner_id", self.learner_id)
        self.session_count = int(d.get("session_count", 0))
        self.total_reviews = int(d.get("total_reviews", 0))
        self.creation_time = float(d.get("creation_time", 0.0))
        if "stability_init" in d:
            self._stability_init = {int(k): float(v) for k, v in d["stability_init"].items()}
        if "difficulty" in d:
            self._difficulty = {int(k): float(v) for k, v in d["difficulty"].items()}
        for cid_str, state_dict in d.get("states", {}).items():
            self._states[int(cid_str)] = ConceptMemoryState.from_dict(state_dict)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.serialize(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "LearnerMemoryProfile":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        profile = cls(
            concept_stability_init={int(k): float(v) for k, v in d.get("stability_init", {}).items()},
            concept_difficulty={int(k): float(v) for k, v in d.get("difficulty", {}).items()},
            learner_id=d.get("learner_id", "default"),
            creation_time=float(d.get("creation_time", 0.0)),
        )
        profile.deserialize(d)
        return profile

    @classmethod
    def load_defaults(
        cls,
        learner_id: str = "default",
        data_dir: str | Path = "data",
    ) -> "LearnerMemoryProfile":
        """Construct a profile from the processed parquet files.

        Reads ``data/processed/concept_stats.parquet`` (produced by Phase 1 graph
        build) and ``data/processed/memory_params.json``. Falls back to a
        reasonable default population S if those files are missing.
        """
        data_dir = Path(data_dir)
        proc = data_dir / "processed"

        try:
            with open(proc / "memory_params.json", encoding="utf-8") as f:
                params = json.load(f)
        except FileNotFoundError:
            params = {"S_population_mean": 7.0}

        concept_stats_path = proc / "concept_stats.parquet"
        if concept_stats_path.exists():
            import pandas as pd

            cs = pd.read_parquet(concept_stats_path)
            stability_init = {int(r.concept_id): float(r.initial_stability) for r in cs.itertuples()}
            difficulty = {int(r.concept_id): float(r.difficulty) for r in cs.itertuples()}
        else:
            try:
                with open(proc / "concept_vocab.json", encoding="utf-8") as f:
                    vocab = json.load(f)
                concept_ids = sorted(
                    set(int(v) for v in vocab.get("assistments", {}).values())
                    | set(int(v) for v in vocab.get("duolingo", {}).values())
                )
            except FileNotFoundError:
                concept_ids = list(range(50))
            s_pop = float(params.get("S_population_mean", 7.0))
            stability_init = {cid: s_pop for cid in concept_ids}
            difficulty = {cid: 0.5 for cid in concept_ids}

        return cls(stability_init, difficulty, learner_id=learner_id)
