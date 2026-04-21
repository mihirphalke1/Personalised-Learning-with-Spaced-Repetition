"""Stochastic simulation of a human learner.

The recall outcome combines the theoretical recall probability from the memory
model with three latent learner traits:

* ``base_ability`` — multiplies recall probability (>0.5 boosts, <0.5 damps)
* ``learning_rate`` — (reserved for future scheduling tweaks)
* ``fatigue_rate`` — sensitivity to session fatigue
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class SimulatedLearner:
    base_ability: float
    learning_rate: float
    fatigue_rate: float
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = np.random.RandomState(int(self.seed))

    @property
    def rng(self) -> np.random.RandomState:
        return self._rng

    def respond(
        self,
        p_recall_base: float,
        fatigue_proxy: float,
    ) -> Tuple[bool, float]:
        """Return ``(correct, response_time_s)`` for a single prompt.

        ``p_recall_base`` should be from the memory model; ``fatigue_proxy`` in
        ``[0, 1]``.
        """
        ability_mod = 0.5 + float(self.base_ability)  # [0.5, 1.5]
        fatigue_mod = 1.0 - float(fatigue_proxy) * float(self.fatigue_rate) * 0.3
        fatigue_mod = float(np.clip(fatigue_mod, 0.4, 1.0))

        p_eff = float(np.clip(float(p_recall_base) * ability_mod * fatigue_mod, 0.05, 0.95))
        correct = bool(self._rng.random() < p_eff)

        mu = np.log(5.0 + 30.0 * (1.0 - p_eff))
        rt = float(self._rng.lognormal(mu, 0.4))
        rt = float(np.clip(rt, 0.5, 120.0))
        return correct, rt

    def get_profile(self) -> dict:
        return {
            "base_ability": float(self.base_ability),
            "learning_rate": float(self.learning_rate),
            "fatigue_rate": float(self.fatigue_rate),
        }

    @classmethod
    def sample(
        cls,
        rng: Optional[np.random.RandomState] = None,
        seed: Optional[int] = None,
    ) -> "SimulatedLearner":
        if rng is None:
            rng = np.random.RandomState(seed)
        return cls(
            base_ability=float(rng.beta(5, 2)),
            learning_rate=float(np.clip(rng.lognormal(0.0, 0.3), 0.5, 2.0)),
            fatigue_rate=float(np.clip(rng.lognormal(0.0, 0.3), 0.5, 2.0)),
            seed=int(rng.randint(0, 1_000_000)),
        )
