"""
PRISM Gymnasium environment.

The RL agent chooses a (concept, action-type) pair at each step. A simulated
learner generates a response conditioned on the current memory state. The
memory model is updated and a reward combines recall gain, mastery bonus,
goal alignment, cognitive penalty, and redundancy penalty.

Observation space
-----------------
Flat ``Box(OBS_DIM,)`` vector built from:

1. GNN embeddings for ``N_CONTEXT_CONCEPTS`` (top-at-risk + recent).
2. Memory features for ``N_MEMORY_CONCEPTS`` (first N concepts, padded).
3. Cognitive context (4 scalars).
4. Learner profile (3 scalars).

Action space
------------
``Discrete(n_concepts * 5 + 1)``: (action_type, concept_id) pairs plus a
terminal ``END_SESSION`` action.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from prism.envs.simulated_learner import SimulatedLearner
from prism.memory.decay import LearnerMemoryProfile
from prism.models.gnn_encoder import KnowledgeGraphEncoder, build_dynamic_node_features


# Action type indices.
REVIEW = 0
INTRODUCE = 1
REINFORCE_PREREQ = 2
INTERLEAVE = 3
DEFER = 4
END_SESSION = 5  # pseudo-type for the terminal action slot.

ACTION_NAMES: Dict[int, str] = {
    REVIEW: "review",
    INTRODUCE: "introduce",
    REINFORCE_PREREQ: "reinforce_prereq",
    INTERLEAVE: "interleave",
    DEFER: "defer",
    END_SESSION: "end_session",
}

N_CONTEXT_CONCEPTS = 10
GNN_DIM = 64
N_MEMORY_CONCEPTS = 50
MEM_FEATURES = 4
COG_DIM = 4
PROFILE_DIM = 3

OBS_DIM = (
    N_CONTEXT_CONCEPTS * GNN_DIM
    + N_MEMORY_CONCEPTS * MEM_FEATURES
    + COG_DIM
    + PROFILE_DIM
)


def decode_action(action: int, n_concepts: int) -> Tuple[int, int]:
    """Return ``(action_type, concept_id)``. ``action_type == END_SESSION``
    indicates the terminal slot (``concept_id`` is ``-1``)."""
    end = n_concepts * 5
    if action == end:
        return END_SESSION, -1
    return int(action) // n_concepts, int(action) % n_concepts


def encode_action(action_type: int, concept_id: int, n_concepts: int) -> int:
    if action_type == END_SESSION:
        return n_concepts * 5
    return int(action_type) * n_concepts + int(concept_id)


class PRISMEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_concepts: int = 50,
        max_steps: int = 20,
        gnn_encoder: Optional[KnowledgeGraphEncoder] = None,
        pyg_graph: Optional[Any] = None,
        graph_edges: Optional[Dict[int, List[int]]] = None,
        concept_stability_init: Optional[Dict[int, float]] = None,
        concept_difficulty: Optional[Dict[int, float]] = None,
        reward_weights: Optional[Dict[str, float]] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.n_concepts = int(n_concepts)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode

        self.graph_edges: Dict[int, List[int]] = {
            int(k): [int(x) for x in v] for k, v in (graph_edges or {}).items()
        }
        self.gnn_encoder = gnn_encoder
        self.pyg_graph = pyg_graph

        if pyg_graph is not None:
            self.static_x = pyg_graph.x.detach().clone()
            self.edge_index = pyg_graph.edge_index.detach().clone()
        else:
            self.static_x = torch.zeros(self.n_concepts, 3, dtype=torch.float)
            self.edge_index = torch.zeros(2, 0, dtype=torch.long)

        self.concept_stability_init = {
            int(k): float(v) for k, v in (concept_stability_init or {i: 7.0 for i in range(self.n_concepts)}).items()
        }
        self.concept_difficulty = {
            int(k): float(v) for k, v in (concept_difficulty or {i: 0.5 for i in range(self.n_concepts)}).items()
        }

        w = reward_weights or {}
        self.w_recall = float(w.get("recall", 0.4))
        self.w_mastery = float(w.get("mastery", 0.2))
        self.w_goal = float(w.get("goal", 0.2))
        self.w_cognitive = float(w.get("cognitive", 0.0))  # curriculum ramps this.
        self.w_redundant = float(w.get("redundant", 0.1))

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_concepts * 5 + 1)

        # Runtime state.
        self._memory: Optional[LearnerMemoryProfile] = None
        self._learner: Optional[SimulatedLearner] = None
        self._current_time: float = 0.0
        self._step_count: int = 0
        self._recent_concepts: List[int] = []
        self._deferred_last: Optional[int] = None
        self._introduced: set = set()
        self._session_interactions: int = 0
        self._session_correct: int = 0
        self._goal_concepts: List[int] = []

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        rng = np.random.RandomState(seed if seed is not None else 0)

        opts = options or {}
        learner_profile = opts.get("learner_profile")
        if isinstance(learner_profile, SimulatedLearner):
            self._learner = learner_profile
        elif isinstance(learner_profile, dict):
            self._learner = SimulatedLearner(
                base_ability=float(learner_profile["base_ability"]),
                learning_rate=float(learner_profile["learning_rate"]),
                fatigue_rate=float(learner_profile["fatigue_rate"]),
                seed=int(rng.randint(0, 1_000_000)),
            )
        else:
            self._learner = SimulatedLearner.sample(rng=rng)

        self._memory = LearnerMemoryProfile(
            self.concept_stability_init,
            self.concept_difficulty,
            learner_id="env_learner",
        )
        self._current_time = 0.0
        self._step_count = 0
        self._recent_concepts = []
        self._deferred_last = None
        self._introduced = set()
        self._session_interactions = 0
        self._session_correct = 0

        goal_n = min(5, self.n_concepts)
        self._goal_concepts = [int(x) for x in rng.choice(self.n_concepts, size=goal_n, replace=False)]

        return self._get_obs(), {"goal_concepts": list(self._goal_concepts)}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        assert self._memory is not None and self._learner is not None, "Call reset() first."

        action_type, concept_id = decode_action(action, self.n_concepts)

        if action_type == END_SESSION:
            self._step_count += 1
            obs = self._get_obs()
            reward = -0.5 if self._session_interactions < 3 else 0.0
            return (
                obs,
                float(reward),
                True,
                False,
                {
                    "action_type": "end_session",
                    "concept_id": -1,
                    "correct": False,
                    "response_time_s": 0.0,
                    "p_recall_before": 0.0,
                    "p_recall_after": 0.0,
                    "fatigue_proxy": self._fatigue_now(),
                    "step_count": self._step_count,
                    "delta_recall": 0.0,
                },
            )

        actual_concept = int(concept_id)

        if action_type == REINFORCE_PREREQ:
            prereqs = self.graph_edges.get(actual_concept, [])
            if prereqs:
                urgencies = [
                    (cid, self._memory.get_state(cid).urgency(self._current_time))
                    for cid in prereqs
                ]
                actual_concept = int(max(urgencies, key=lambda x: x[1])[0])

        state = self._memory.get_state(actual_concept)
        p_before = state.recall_probability(self._current_time)
        fatigue = self._fatigue_now()

        if action_type == DEFER:
            correct = False
            rt = 0.0
            self._deferred_last = actual_concept
        else:
            correct, rt = self._learner.respond(p_before, fatigue)
            self._memory.update(actual_concept, self._current_time, correct)
            self._introduced.add(actual_concept)
            self._session_interactions += 1
            if correct:
                self._session_correct += 1
            self._deferred_last = None
            self._recent_concepts = ([actual_concept] + self._recent_concepts)[:5]

        p_after = self._memory.get_state(actual_concept).recall_probability(self._current_time)

        # Advance time: roughly rt-seconds of cognitive load worth of elapsed days.
        minutes = (1.0 + rt / 60.0)
        self._current_time += minutes / 1440.0  # minutes -> days
        self._step_count += 1

        fatigue_now = self._fatigue_now()
        delta_recall = float(np.clip(p_after - p_before, -1.0, 1.0))
        mastery_bonus = 1.0 if (correct and p_before < 0.5) else 0.0
        goal_align = 1.0 if actual_concept in self._goal_concepts else 0.0
        cog_penalty = fatigue_now * 0.5 if action_type != DEFER else 0.0
        redundant_penalty = 1.0 if (p_before > 0.9 and action_type == REVIEW) else 0.0

        reward = (
            self.w_recall * delta_recall
            + self.w_mastery * mastery_bonus
            + self.w_goal * goal_align
            - self.w_cognitive * cog_penalty
            - self.w_redundant * redundant_penalty
        )

        terminated = False
        truncated = self._step_count >= self.max_steps

        info = {
            "action_type": ACTION_NAMES.get(action_type, "unknown"),
            "concept_id": int(actual_concept),
            "correct": bool(correct),
            "response_time_s": float(rt),
            "p_recall_before": float(p_before),
            "p_recall_after": float(p_after),
            "fatigue_proxy": float(fatigue_now),
            "step_count": int(self._step_count),
            "delta_recall": float(delta_recall),
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> None:
        if self.render_mode == "human":
            print(
                f"Step {self._step_count}/{self.max_steps} | "
                f"Time {self._current_time:.3f}d | "
                f"Interactions {self._session_interactions} | "
                f"Accuracy {self._session_correct}/{max(1, self._session_interactions)}"
            )

    # ------------------------------------------------------------------
    # Action masking
    # ------------------------------------------------------------------

    def get_action_mask(self) -> np.ndarray:
        """Return a boolean vector of shape ``(n_actions,)``; True = allowed."""
        n = self.n_concepts
        mask = np.ones(n * 5 + 1, dtype=bool)

        # INTRODUCE only for unseen concepts.
        for cid in self._introduced:
            if 0 <= cid < n:
                mask[INTRODUCE * n + cid] = False

        # REINFORCE_PREREQ only if the concept has prerequisites in the graph.
        for cid in range(n):
            if cid not in self.graph_edges or not self.graph_edges[cid]:
                mask[REINFORCE_PREREQ * n + cid] = False

        # DEFER blocked twice in a row for the same concept.
        if self._deferred_last is not None and 0 <= self._deferred_last < n:
            mask[DEFER * n + self._deferred_last] = False

        return mask

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _fatigue_now(self) -> float:
        return float(1.0 - math.exp(-self._session_interactions / 20.0))

    def _get_obs(self) -> np.ndarray:
        parts: List[np.ndarray] = []
        assert self._memory is not None

        at_risk = self._memory.get_top_at_risk(self._current_time, k=5)
        recent = self._recent_concepts[:5]
        context_ids: List[int] = []
        for cid in at_risk + recent:
            cid = int(cid)
            if cid not in context_ids:
                context_ids.append(cid)
            if len(context_ids) >= N_CONTEXT_CONCEPTS:
                break
        # Pad with zeros (concept 0) if too few.
        while len(context_ids) < N_CONTEXT_CONCEPTS:
            context_ids.append(context_ids[-1] if context_ids else 0)

        if self.gnn_encoder is not None and self.static_x.shape[0] >= 1:
            with torch.no_grad():
                all_ids = list(range(min(self.n_concepts, self.static_x.shape[0])))
                dyn_x = build_dynamic_node_features(
                    self.static_x, self._memory, all_ids, self._current_time
                )
                emb = self.gnn_encoder(dyn_x, self.edge_index).detach().cpu().numpy()
            rows = []
            for cid in context_ids:
                idx = min(cid, emb.shape[0] - 1) if emb.shape[0] > 0 else 0
                if emb.shape[0] == 0:
                    rows.append(np.zeros(GNN_DIM, dtype=np.float32))
                else:
                    rows.append(emb[idx].astype(np.float32))
            context_emb = np.stack(rows, axis=0)
        else:
            context_emb = np.zeros((N_CONTEXT_CONCEPTS, GNN_DIM), dtype=np.float32)
        parts.append(context_emb.flatten())

        mem_ids = list(range(min(N_MEMORY_CONCEPTS, self.n_concepts)))
        mem_vec = self._memory.get_memory_vector(mem_ids, self._current_time)
        if len(mem_ids) < N_MEMORY_CONCEPTS:
            pad = np.zeros((N_MEMORY_CONCEPTS - len(mem_ids), MEM_FEATURES), dtype=np.float32)
            mem_vec = np.vstack([mem_vec, pad])
        parts.append(mem_vec.astype(np.float32).flatten())

        fatigue = self._fatigue_now()
        pace = min(1.0, self._session_interactions / max(1.0, float(self._step_count) + 1e-9))
        rolling_acc = self._session_correct / max(1, self._session_interactions)
        session_pos_norm = min(1.0, self._step_count / max(1, self.max_steps))
        parts.append(np.array([fatigue, pace, rolling_acc, session_pos_norm], dtype=np.float32))

        p = self._learner.get_profile() if self._learner is not None else {}
        ability = float(p.get("base_ability", 0.5))
        lr = float(p.get("learning_rate", 1.0)) / 2.0
        session_log = math.log1p(self._memory.session_count) / math.log1p(100.0)
        parts.append(np.array([ability, lr, session_log], dtype=np.float32))

        obs = np.concatenate(parts).astype(np.float32)
        assert obs.shape == (OBS_DIM,), f"expected obs shape {(OBS_DIM,)}, got {obs.shape}"
        return obs


# ----------------------------------------------------------------------
# convenience: construct an env hooked up to the real Phase-1 graph
# ----------------------------------------------------------------------


def build_env_from_artefacts(
    data_dir: str | Path = "data",
    n_concepts: Optional[int] = None,
    max_steps: int = 20,
    gnn_encoder: Optional[KnowledgeGraphEncoder] = None,
    reward_weights: Optional[Dict[str, float]] = None,
) -> PRISMEnv:
    """Construct a :class:`PRISMEnv` backed by ``concept_stats.parquet`` +
    ``pyg_graph.pt`` + ``knowledge_graph.gpickle``.

    If ``n_concepts`` is ``None``, uses the full concept set from
    ``concept_stats.parquet``.
    """
    import pickle
    import pandas as pd

    data_dir = Path(data_dir)
    proc = data_dir / "processed"
    graph_dir = data_dir / "graph"

    stats_path = proc / "concept_stats.parquet"
    stats = pd.read_parquet(stats_path) if stats_path.exists() else None

    pyg_graph = None
    pyg_path = graph_dir / "pyg_graph.pt"
    if pyg_path.exists():
        pyg_graph = torch.load(pyg_path, map_location="cpu", weights_only=False)

    graph_edges: Dict[int, List[int]] = {}
    pickle_path = graph_dir / "knowledge_graph.gpickle"
    if pickle_path.exists():
        with open(pickle_path, "rb") as f:
            g = pickle.load(f)
        for target in g.nodes():
            preds = [int(u) for u in g.predecessors(int(target))]
            if preds:
                graph_edges[int(target)] = preds

    if stats is not None:
        if n_concepts is None:
            n = int(stats["concept_id"].max()) + 1
        else:
            n = int(n_concepts)
        stability_init = {int(r.concept_id): float(r.initial_stability) for r in stats.itertuples() if int(r.concept_id) < n}
        difficulty = {int(r.concept_id): float(r.difficulty) for r in stats.itertuples() if int(r.concept_id) < n}
    else:
        n = int(n_concepts) if n_concepts is not None else 50
        stability_init = {i: 7.0 for i in range(n)}
        difficulty = {i: 0.5 for i in range(n)}

    # Clip graph edges to n.
    graph_edges = {
        int(t): [int(s) for s in srcs if int(s) < n]
        for t, srcs in graph_edges.items()
        if int(t) < n
    }
    graph_edges = {k: v for k, v in graph_edges.items() if v}

    return PRISMEnv(
        n_concepts=n,
        max_steps=max_steps,
        gnn_encoder=gnn_encoder,
        pyg_graph=pyg_graph,
        graph_edges=graph_edges,
        concept_stability_init=stability_init,
        concept_difficulty=difficulty,
        reward_weights=reward_weights,
    )
