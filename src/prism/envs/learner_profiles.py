"""Sample, save, and load learner profiles for evaluation batches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from prism.envs.simulated_learner import SimulatedLearner


def sample_profile(
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
) -> SimulatedLearner:
    return SimulatedLearner.sample(rng=rng, seed=seed)


def sample_profiles(
    n: int,
    seed: int = 0,
) -> List[SimulatedLearner]:
    rng = np.random.RandomState(int(seed))
    return [SimulatedLearner.sample(rng=rng) for _ in range(int(n))]


def save_profile(profile: SimulatedLearner, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**profile.get_profile(), "seed": int(profile.seed)}, f, indent=2)


def load_profile(path: str | Path) -> SimulatedLearner:
    with open(Path(path), encoding="utf-8") as f:
        d = json.load(f)
    return SimulatedLearner(
        base_ability=float(d["base_ability"]),
        learning_rate=float(d["learning_rate"]),
        fatigue_rate=float(d["fatigue_rate"]),
        seed=int(d.get("seed", 0)),
    )


def save_profiles(profiles: List[SimulatedLearner], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = [{**p.get_profile(), "seed": int(p.seed)} for p in profiles]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2)


def load_profiles(path: str | Path) -> List[SimulatedLearner]:
    with open(Path(path), encoding="utf-8") as f:
        arr = json.load(f)
    return [
        SimulatedLearner(
            base_ability=float(d["base_ability"]),
            learning_rate=float(d["learning_rate"]),
            fatigue_rate=float(d["fatigue_rate"]),
            seed=int(d.get("seed", 0)),
        )
        for d in arr
    ]
