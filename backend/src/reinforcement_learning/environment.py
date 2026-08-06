"""
Gymnasium environment for the RL scheduling agent.

One step = one daily review slot.  At each step the environment selects the
most-urgent candidate concept (lowest current retrievability among seen
concepts), exposes its 69-dimensional state vector to the agent, and
executes the chosen action.

Observation (Box, float32, shape=(69,))
---------------------------------------
    [  0:64 ]  GAT embedding of the candidate concept
    [ 64    ]  stability / 365          (normalised to ~[0, 1])
    [ 65    ]  difficulty               ([0.05, 0.95] from MemoryModel)
    [ 66    ]  retrievability           ([0, 1])
    [ 67    ]  days_since_review / 30   (capped at 1.0; 0 if never seen)
    [ 68    ]  cognitive load           ([0, 1])

Actions (Discrete(5))
---------------------
    0  REVIEW            — present the candidate concept as-is
    1  NEW_CONCEPT       — introduce a random unseen concept instead
    2  REINFORCE_PREREQ  — present the prerequisite of the candidate with
                           the lowest R (or the candidate if no prereq seen)
    3  INTERLEAVE_RELATED — present a successor or sibling concept from the
                            graph (or the candidate if none found)
    4  DEFER             — present nothing this step (small time penalty)

Reward
------
    REVIEW / NEW_CONCEPT / REINFORCE / INTERLEAVE:
        r = (1 − R_before) × correct  −  0.3 × cognitive_load
    DEFER:
        r = −0.02

Episode
-------
    - Length: max_steps (default 40) × 1 day each
    - Reset: fresh simulated learner; then present warmup_n random concepts
      on days −warmup_n … −1 to seed realistic (S, D) states before day 0.

Usage
-----
    from src.reinforcement_learning.environment import make_env
    env = make_env(...)
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.cognitive_load.estimator import CognitiveLoadEstimator
from src.memory.memory_model import _retrievability, _parse_timestamp
from src.reinforcement_learning.simulated_learner import SimulatedLearner


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

OBS_DIM   = 69
N_ACTIONS = 5
_T0       = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)

# Reward shaping coefficients
_TERMINAL_BONUS_COEF   = 5.0   # β · mean(R_final) added at episode end
_OVER_REVIEW_THRESHOLD = 0.85  # concepts above this R are already well-retained
_OVER_REVIEW_PENALTY   = -0.1  # flat penalty for reviewing over-retained concepts


class Action(IntEnum):
    REVIEW             = 0
    NEW_CONCEPT        = 1
    REINFORCE_PREREQ   = 2
    INTERLEAVE_RELATED = 3
    DEFER              = 4


# ─────────────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────────────

class SRSEnv(gym.Env):
    """Spaced-repetition scheduling environment.

    Parameters
    ----------
    learner : SimulatedLearner
        The student model.  Will be reset at each episode start.
    nx_graph
        The underlying NetworkX DiGraph from ConceptGraph.graph.
    gat_embeddings : ndarray, shape (N, 64)
        Pre-computed GAT node embeddings.
    label_to_idx : dict[str, int]
        Maps concept label → row index in gat_embeddings.
    all_labels : list[str]
        All 101 concept labels (in index order).
    load_estimator : CognitiveLoadEstimator
        Stateful cognitive-load estimator; reset each episode.
    max_steps : int
        Number of review slots per episode.
    warmup_n : int
        Concepts pre-seeded in the N days before episode start.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        learner:        SimulatedLearner,
        nx_graph,
        gat_embeddings: np.ndarray,
        label_to_idx:   dict[str, int],
        all_labels:     list[str],
        load_estimator: CognitiveLoadEstimator,
        max_steps:      int   = 40,
        warmup_n:       int   = 8,
    ) -> None:
        super().__init__()
        self.learner       = learner
        self.nx_graph      = nx_graph
        self.embeddings    = gat_embeddings.astype(np.float32)
        self.label_to_idx  = label_to_idx
        self.all_labels    = list(all_labels)
        self.load_est      = load_estimator
        self.max_steps     = max_steps
        self.warmup_n      = warmup_n

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        # Runtime state (populated in reset)
        self._rng:          Optional[np.random.Generator] = None
        self._step_count:   int       = 0
        self._current_time: datetime  = _T0
        self._seen:         set[str]  = set()
        self._candidate:    str       = self.all_labels[0]
        self._student_id_counter: int = 0

    # ── Gymnasium interface ───────────────────────────────────────────────────

    def reset(
        self,
        seed:    Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        elif self._rng is None:
            self._rng = np.random.default_rng()

        # Fresh student each episode
        self._student_id_counter += 1
        self.learner.reset(student_id=self._student_id_counter)
        self.load_est.reset()

        self._step_count   = 0
        self._current_time = _T0
        self._seen         = set()

        # Pre-warm: present warmup_n random concepts on days −warmup_n … −1
        warmup_labels = self._rng.choice(
            self.all_labels, size=self.warmup_n, replace=False
        ).tolist()
        for i, label in enumerate(warmup_labels):
            day_offset = -(self.warmup_n - i)
            t = _T0 + timedelta(days=day_offset)
            self.learner.respond(label, t)
            self._seen.add(label)

        self._candidate = self._select_candidate()
        return self._obs(), {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.action_space.contains(action), f"Invalid action {action}"

        # Execute action
        concept, response = self._execute(action)

        # Reward
        reward = self._reward(action, concept, response)

        # Advance time by one day
        self._current_time += timedelta(days=1)
        self._step_count   += 1

        terminated = False
        truncated  = self._step_count >= self.max_steps

        # Terminal retention bonus: encourage long-term consolidation
        if truncated and self._seen:
            final_rs = [
                self.learner.retrievability(lbl, self._current_time)
                for lbl in self._seen
            ]
            reward += _TERMINAL_BONUS_COEF * float(np.mean(final_rs))

        # Select next candidate
        self._candidate = self._select_candidate()
        obs  = self._obs()
        info = {
            "concept_presented": concept,
            "correct":           response.correct if response else None,
            "r_before":          response.r_before if response else None,
        }
        return obs, reward, terminated, truncated, info

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        label = self._candidate
        idx   = self.label_to_idx.get(label, 0)
        emb   = self.embeddings[idx]               # (64,)

        state = self.learner.memory_state(label)
        r     = self.learner.retrievability(label, self._current_time)

        days_since = 0.0
        if state.last_reviewed is not None:
            days_since = (
                self._current_time - state.last_reviewed
            ).total_seconds() / 86_400.0

        load = self.load_est.estimate(label, rt_ms=21_277.0)  # peek (no state change)

        mem = np.array([
            state.stability / 365.0,
            state.difficulty,
            r,
            min(days_since / 30.0, 1.0),
        ], dtype=np.float32)

        return np.concatenate([emb, mem, [load]], dtype=np.float32)

    def _select_candidate(self) -> str:
        """Concept with lowest retrievability among seen concepts."""
        if not self._seen:
            return self._rng.choice(self.all_labels)
        Rs = {
            lbl: self.learner.retrievability(lbl, self._current_time)
            for lbl in self._seen
        }
        return min(Rs, key=Rs.get)

    def _execute(self, action: int) -> tuple[Optional[str], object]:
        cand = self._candidate

        if action == Action.DEFER:
            return None, None

        elif action == Action.NEW_CONCEPT:
            unseen = [l for l in self.all_labels if l not in self._seen]
            if unseen:
                concept = self._rng.choice(unseen)
            else:
                concept = cand

        elif action == Action.REINFORCE_PREREQ:
            prereqs = [
                p for p in self.nx_graph.predecessors(cand)
                if p in self._seen
            ]
            if prereqs:
                Rs = {p: self.learner.retrievability(p, self._current_time)
                      for p in prereqs}
                concept = min(Rs, key=Rs.get)
            else:
                # No seen prereq — try any prereq (introduce it)
                all_prereqs = list(self.nx_graph.predecessors(cand))
                if all_prereqs:
                    concept = self._rng.choice(all_prereqs)
                else:
                    concept = cand

        elif action == Action.INTERLEAVE_RELATED:
            succs = list(self.nx_graph.successors(cand))
            if not succs:
                preds = list(self.nx_graph.predecessors(cand))
                siblings = [
                    s for p in preds
                    for s in self.nx_graph.successors(p)
                    if s != cand
                ]
                succs = siblings
            if succs:
                concept = self._rng.choice(succs)
            else:
                concept = cand

        else:  # REVIEW
            concept = cand

        resp = self.learner.respond(concept, self._current_time)
        self._seen.add(concept)
        return concept, resp

    def _reward(self, action: int, concept: Optional[str], response) -> float:
        if action == Action.DEFER or response is None:
            return -0.02

        r_before = float(response.r_before)
        correct  = int(response.correct)

        load = float(self.load_est.observe(concept, response.rt_ms, correct))

        retention_gain   = (1.0 - r_before) * correct
        load_penalty     = 0.3 * load
        over_review      = _OVER_REVIEW_PENALTY if r_before > _OVER_REVIEW_THRESHOLD else 0.0
        return float(retention_gain - load_penalty + over_review)


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def make_env(
    df_path:          str = "data/processed/assistments_interactions.csv",
    graph_path:       str = "data/processed/concept_graph.pkl",
    gat_ckpt_path:    str = "results/gat_encoder.pt",
    learner_path:     str = "results/simulated_learner.json",
    load_est_path:    str = "results/cognitive_load_estimator.json",
    max_steps:        int = 40,
    warmup_n:         int = 8,
    rng_seed:         int = 0,
) -> SRSEnv:
    """Convenience factory: load all artefacts and return a ready SRSEnv."""
    import pickle
    from pathlib import Path
    import torch
    import pandas as pd

    df      = pd.read_csv(df_path)
    graph   = pickle.load(open(graph_path, "rb"))
    ckpt    = torch.load(gat_ckpt_path, map_location="cpu", weights_only=False)
    learner = SimulatedLearner.load(learner_path, df=df, rng_seed=rng_seed)
    load_est = CognitiveLoadEstimator.load(load_est_path)

    gat_embeddings = ckpt["embeddings"].numpy()  # (101, 64)
    label_to_idx   = {lbl: i for i, lbl in enumerate(ckpt["node_labels"])}
    all_labels     = list(ckpt["node_labels"])

    env = SRSEnv(
        learner        = learner,
        nx_graph       = graph.graph,
        gat_embeddings = gat_embeddings,
        label_to_idx   = label_to_idx,
        all_labels     = all_labels,
        load_estimator = load_est,
        max_steps      = max_steps,
        warmup_n       = warmup_n,
    )
    env.reset(seed=rng_seed)
    return env
