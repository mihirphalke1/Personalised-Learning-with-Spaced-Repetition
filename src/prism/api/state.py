"""
Process-wide, thread-safe stores for the PRISM API.

Separated from ``main.py`` so tests can reset state between runs and routers
can share the same singletons without circular imports.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from prism.envs.prism_env import OBS_DIM, PRISMEnv, build_env_from_artefacts
from prism.envs.simulated_learner import SimulatedLearner
from prism.memory.decay import LearnerMemoryProfile


# ---------------------------------------------------------------------------
# session container
# ---------------------------------------------------------------------------


@dataclass
class ActiveSession:
    session_id: str
    learner_id: str
    env: PRISMEnv
    max_steps: int
    step: int = 0
    done: bool = False
    total_reward: float = 0.0
    last_action: Optional[Dict[str, Any]] = None
    recent_concepts: List[int] = field(default_factory=list)
    goal_concepts: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# singleton state
# ---------------------------------------------------------------------------


class PRISMState:
    """Shared in-memory stores backed by the Phase-1 artefacts on disk."""

    def __init__(self, data_dir: str | Path = "data", checkpoints_dir: str | Path = "checkpoints"):
        self.data_dir = Path(data_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self._lock = threading.RLock()

        self.learners: Dict[str, Dict[str, Any]] = {}
        self.profiles: Dict[str, LearnerMemoryProfile] = {}
        self.sessions: Dict[str, ActiveSession] = {}

        self._graph_data: Optional[Dict[str, Any]] = None
        self._policy: Optional[Any] = None
        self._n_concepts: int = 30
        self._reload_graph()
        self._try_load_policy()

    # ---- graph -----------------------------------------------------------

    def _reload_graph(self) -> None:
        graph_path = self.data_dir / "processed" / "graph_data.json"
        if graph_path.exists():
            with open(graph_path, encoding="utf-8") as f:
                self._graph_data = json.load(f)
            if self._graph_data.get("nodes"):
                self._n_concepts = max(
                    self._n_concepts,
                    max(int(n["id"]) for n in self._graph_data["nodes"]) + 1,
                )

    @property
    def graph_data(self) -> Optional[Dict[str, Any]]:
        return self._graph_data

    @property
    def n_concepts(self) -> int:
        return int(self._n_concepts)

    # ---- policy ----------------------------------------------------------

    def _try_load_policy(self) -> None:
        if not self.checkpoints_dir.exists():
            return
        candidates = sorted(self.checkpoints_dir.glob("prism_ppo_*_best.pt"))
        if not candidates:
            candidates = sorted(self.checkpoints_dir.glob("prism_ppo_*.pt"))
        if not candidates:
            return
        try:
            import torch

            from prism.models.policy_network import PRISMActorCritic

            n_actions = self._n_concepts * 5 + 1
            policy = PRISMActorCritic(obs_dim=OBS_DIM, n_actions=n_actions)
            policy.load_state_dict(torch.load(candidates[-1], map_location="cpu"))
            policy.eval()
            self._policy = policy
        except Exception:
            self._policy = None

    @property
    def policy(self) -> Optional[Any]:
        return self._policy

    @property
    def policy_loaded(self) -> bool:
        return self._policy is not None

    @property
    def graph_loaded(self) -> bool:
        return self._graph_data is not None

    # ---- session factory -------------------------------------------------

    def build_env(self, n_concepts: Optional[int] = None, max_steps: int = 20) -> PRISMEnv:
        n = int(n_concepts) if n_concepts is not None else self._n_concepts
        try:
            return build_env_from_artefacts(
                data_dir=self.data_dir, n_concepts=n, max_steps=max_steps
            )
        except FileNotFoundError:
            return PRISMEnv(n_concepts=n, max_steps=max_steps)

    def build_profile(self, learner_id: str) -> LearnerMemoryProfile:
        """Return the persisted memory profile for ``learner_id``, creating
        a fresh one from Phase-1 defaults when missing."""
        if learner_id in self.profiles:
            return self.profiles[learner_id]
        profile = LearnerMemoryProfile.load_defaults(learner_id=learner_id, data_dir=self.data_dir)
        self.profiles[learner_id] = profile
        return profile

    # ---- policy inference -----------------------------------------------

    def select_action(
        self,
        session: ActiveSession,
        rng: Optional[np.random.RandomState] = None,
    ) -> int:
        """Greedy-argmax from the PPO policy, masked-random fallback."""
        mask_np = session.env.get_action_mask()
        if self._policy is not None:
            try:
                import torch

                obs = session.env._get_obs()
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    mask_t = torch.as_tensor(mask_np, dtype=torch.bool).unsqueeze(0)
                    dist, _ = self._policy(obs_t, mask_t)
                    return int(dist.probs.argmax(dim=-1).item())
            except Exception:
                pass
        valid = np.where(mask_np)[0]
        if rng is None:
            rng = np.random.RandomState(int(session.step))
        return int(rng.choice(valid))

    # ---- thread safety ---------------------------------------------------

    def lock(self) -> threading.RLock:
        return self._lock


_state: Optional[PRISMState] = None


def get_state() -> PRISMState:
    global _state
    if _state is None:
        _state = PRISMState()
    return _state


def set_state(new_state: PRISMState) -> None:
    """Used by the test fixture to swap in a fresh state for each test."""
    global _state
    _state = new_state


def reset_state() -> None:
    global _state
    _state = None
