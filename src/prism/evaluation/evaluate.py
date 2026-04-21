"""
Unified evaluation harness.

Simulates N learners, runs each through every scheduler (SM-2, FSRS, HLR,
random, and — if a checkpoint is provided — PRISM), and records:

* ``retention@7d`` / ``@30d`` / ``@90d``: average recall probability at those
  horizons after the session ends, using the learner's true memory state.
* ``efficiency``: mean ``delta_recall`` per review.
* ``cognitive_load``: mean fatigue during the session.
* ``goal_alignment``: fraction of reviews that touched a goal concept.

Writes ``data/results/eval_summary.json`` and ``.../eval_summary.csv``.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from prism.baselines import (
    FSRSScheduler,
    HLRScheduler,
    RandomScheduler,
    SM2Scheduler,
)
from prism.envs.prism_env import (
    END_SESSION,
    OBS_DIM,
    PRISMEnv,
    REVIEW,
    encode_action,
)
from prism.envs.simulated_learner import SimulatedLearner
from prism.memory.decay import LearnerMemoryProfile


# ---------------------------------------------------------------------------
# config & result types
# ---------------------------------------------------------------------------


@dataclass
class EvaluationConfig:
    n_learners: int = 20
    n_concepts: int = 30
    max_steps: int = 20
    goal_concepts_n: int = 5
    seed: int = 0
    results_dir: str = "data/results"


@dataclass
class SchedulerResult:
    name: str
    retention_7d: float
    retention_30d: float
    retention_90d: float
    efficiency: float
    cognitive_load: float
    goal_alignment: float
    mean_reward: float
    n_episodes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class _EpisodeMetrics:
    retention_7d: float
    retention_30d: float
    retention_90d: float
    efficiency: float
    cognitive_load: float
    goal_alignment: float
    mean_reward: float


# ---------------------------------------------------------------------------
# baseline rollout
# ---------------------------------------------------------------------------


def run_baseline_episode(
    scheduler: Any,
    env: PRISMEnv,
    max_steps: int,
    rng: np.random.RandomState,
) -> _EpisodeMetrics:
    obs, info = env.reset(seed=int(rng.randint(0, 1_000_000)))
    goal_concepts = set(int(x) for x in info.get("goal_concepts", []))

    deltas: List[float] = []
    fatigues: List[float] = []
    rewards: List[float] = []
    goal_hits = 0
    n_reviews = 0

    for _ in range(max_steps):
        cid = int(scheduler.select_action(env._current_time))
        cid = max(0, min(env.n_concepts - 1, cid))
        action = encode_action(REVIEW, cid, env.n_concepts)
        obs, reward, terminated, truncated, step_info = env.step(action)
        scheduler.update(cid, env._current_time, bool(step_info["correct"]))

        deltas.append(float(step_info["delta_recall"]))
        fatigues.append(float(step_info["fatigue_proxy"]))
        rewards.append(float(reward))
        if cid in goal_concepts:
            goal_hits += 1
        n_reviews += 1
        if terminated or truncated:
            break

    retention_7d, retention_30d, retention_90d = _compute_retention(env, [7.0, 30.0, 90.0])
    return _EpisodeMetrics(
        retention_7d=retention_7d,
        retention_30d=retention_30d,
        retention_90d=retention_90d,
        efficiency=float(np.mean(deltas)) if deltas else 0.0,
        cognitive_load=float(np.mean(fatigues)) if fatigues else 0.0,
        goal_alignment=float(goal_hits / max(1, n_reviews)),
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
    )


# ---------------------------------------------------------------------------
# PRISM rollout
# ---------------------------------------------------------------------------


def run_prism_episode(
    policy: Any,  # PRISMActorCritic
    env: PRISMEnv,
    max_steps: int,
    rng: np.random.RandomState,
) -> _EpisodeMetrics:
    import torch

    obs, info = env.reset(seed=int(rng.randint(0, 1_000_000)))
    goal_concepts = set(int(x) for x in info.get("goal_concepts", []))

    deltas: List[float] = []
    fatigues: List[float] = []
    rewards: List[float] = []
    goal_hits = 0
    n_reviews = 0

    for _ in range(max_steps):
        mask_np = env.get_action_mask()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.as_tensor(mask_np, dtype=torch.bool).unsqueeze(0)
            dist, _ = policy(obs_t, mask_t)
            action = int(dist.probs.argmax(dim=-1).item())
        obs, reward, terminated, truncated, step_info = env.step(action)

        if step_info["action_type"] != "end_session":
            deltas.append(float(step_info["delta_recall"]))
            fatigues.append(float(step_info["fatigue_proxy"]))
            rewards.append(float(reward))
            if int(step_info["concept_id"]) in goal_concepts:
                goal_hits += 1
            n_reviews += 1
        if terminated or truncated:
            break

    retention_7d, retention_30d, retention_90d = _compute_retention(env, [7.0, 30.0, 90.0])
    return _EpisodeMetrics(
        retention_7d=retention_7d,
        retention_30d=retention_30d,
        retention_90d=retention_90d,
        efficiency=float(np.mean(deltas)) if deltas else 0.0,
        cognitive_load=float(np.mean(fatigues)) if fatigues else 0.0,
        goal_alignment=float(goal_hits / max(1, n_reviews)),
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
    )


# ---------------------------------------------------------------------------
# retention measurement
# ---------------------------------------------------------------------------


def _compute_retention(env: PRISMEnv, horizons_days: List[float]) -> List[float]:
    mem = env._memory
    if mem is None:
        return [0.0 for _ in horizons_days]
    reviewed_states = [s for s in mem.states.values() if s.n_reviews > 0]
    if not reviewed_states:
        return [0.0 for _ in horizons_days]

    end_time = env._current_time
    out: List[float] = []
    for horizon in horizons_days:
        probe_time = end_time + horizon
        probs = [s.recall_probability(probe_time) for s in reviewed_states]
        out.append(float(np.mean(probs)))
    return out


# ---------------------------------------------------------------------------
# evaluate one scheduler across N learners
# ---------------------------------------------------------------------------


def evaluate_scheduler(
    scheduler_factory,
    env: PRISMEnv,
    cfg: EvaluationConfig,
) -> SchedulerResult:
    rng = np.random.RandomState(cfg.seed)
    episodes: List[_EpisodeMetrics] = []
    name: Optional[str] = None

    for i in range(cfg.n_learners):
        scheduler = scheduler_factory()
        if name is None:
            name = getattr(scheduler, "name", scheduler.__class__.__name__)
        ep = run_baseline_episode(scheduler, env, cfg.max_steps, rng)
        episodes.append(ep)

    return SchedulerResult(
        name=str(name),
        retention_7d=float(np.mean([e.retention_7d for e in episodes])),
        retention_30d=float(np.mean([e.retention_30d for e in episodes])),
        retention_90d=float(np.mean([e.retention_90d for e in episodes])),
        efficiency=float(np.mean([e.efficiency for e in episodes])),
        cognitive_load=float(np.mean([e.cognitive_load for e in episodes])),
        goal_alignment=float(np.mean([e.goal_alignment for e in episodes])),
        mean_reward=float(np.mean([e.mean_reward for e in episodes])),
        n_episodes=len(episodes),
    )


def evaluate_prism(
    policy: Any,
    env: PRISMEnv,
    cfg: EvaluationConfig,
) -> SchedulerResult:
    rng = np.random.RandomState(cfg.seed)
    episodes: List[_EpisodeMetrics] = [
        run_prism_episode(policy, env, cfg.max_steps, rng) for _ in range(cfg.n_learners)
    ]
    return SchedulerResult(
        name="prism",
        retention_7d=float(np.mean([e.retention_7d for e in episodes])),
        retention_30d=float(np.mean([e.retention_30d for e in episodes])),
        retention_90d=float(np.mean([e.retention_90d for e in episodes])),
        efficiency=float(np.mean([e.efficiency for e in episodes])),
        cognitive_load=float(np.mean([e.cognitive_load for e in episodes])),
        goal_alignment=float(np.mean([e.goal_alignment for e in episodes])),
        mean_reward=float(np.mean([e.mean_reward for e in episodes])),
        n_episodes=len(episodes),
    )


# ---------------------------------------------------------------------------
# top-level
# ---------------------------------------------------------------------------


def evaluate_all(
    cfg: Optional[EvaluationConfig] = None,
    prism_checkpoint: Optional[str | Path] = None,
    env_factory=None,
) -> Dict[str, Any]:
    cfg = cfg or EvaluationConfig()
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)

    if env_factory is None:
        env_factory = lambda: PRISMEnv(n_concepts=cfg.n_concepts, max_steps=cfg.max_steps)

    concept_ids = list(range(cfg.n_concepts))

    results: List[SchedulerResult] = []
    for factory in (
        lambda: SM2Scheduler(concept_ids),
        lambda: FSRSScheduler(concept_ids),
        lambda: HLRScheduler(concept_ids),
        lambda: RandomScheduler(concept_ids, seed=cfg.seed),
    ):
        env = env_factory()
        res = evaluate_scheduler(factory, env, cfg)
        results.append(res)

    if prism_checkpoint is not None and Path(prism_checkpoint).exists():
        import torch

        from prism.models.policy_network import PRISMActorCritic

        env = env_factory()
        n_actions = env.action_space.n
        policy = PRISMActorCritic(obs_dim=OBS_DIM, n_actions=n_actions)
        policy.load_state_dict(torch.load(prism_checkpoint, map_location="cpu"))
        policy.eval()
        results.append(evaluate_prism(policy, env, cfg))

    summary = {
        "config": asdict(cfg),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": [r.to_dict() for r in results],
    }
    json_path = Path(cfg.results_dir) / "eval_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = Path(cfg.results_dir) / "eval_summary.csv"
    fieldnames = list(results[0].to_dict().keys()) if results else []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r.to_dict())

    return summary
