#!/usr/bin/env python
"""
Compare old vs new reward-shaped PPO agent against the greedy baseline.

Runs 100 simulation episodes for each of three policies using the SAME
updated reward function (terminal retention bonus + over-review penalty):
  1. Greedy (always REVIEW the most urgent concept)
  2. RL-PPO v1  (trained with original reward)
  3. RL-PPO v2  (trained with shaped reward)

Usage (from backend/ with venv active):
    python scripts/compare_reward_shaping.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from src.reinforcement_learning.environment import SRSEnv, Action, make_env


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_ENV_KWARGS = dict(
    df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
    graph_path    = str(_BACKEND / "data/processed/concept_graph.pkl"),
    gat_ckpt_path = str(_BACKEND / "results/gat_encoder.pt"),
    learner_path  = str(_BACKEND / "results/simulated_learner.json"),
    load_est_path = str(_BACKEND / "results/cognitive_load_estimator.json"),
    max_steps     = 40,
    warmup_n      = 8,
)


def _fresh_env(rng_seed: int = 0) -> SRSEnv:
    return make_env(**_ENV_KWARGS, rng_seed=rng_seed)


def _load_policy(ckpt_path: Path, vn_path: Path, env: SRSEnv):
    """Returns (model, vecnorm | None)."""
    model = PPO.load(str(ckpt_path), env=DummyVecEnv([lambda: env]))
    if vn_path.exists():
        vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: env]))
        vn.training    = False
        vn.norm_reward = False
        return model, vn
    return model, None


def _simulate(
    env:        SRSEnv,
    model,
    vecnorm,
    n_episodes: int,
    seed_base:  int = 0,
) -> dict:
    rewards, retentions, corrects = [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        ep_reward, ep_corrects = 0.0, []

        for _ in range(env.max_steps):
            if model == "greedy":
                action = int(Action.REVIEW)
            else:
                obs_in = obs.copy().astype(np.float32)
                if vecnorm is not None:
                    obs_in = vecnorm.normalize_obs(obs_in)
                action, _ = model.predict(obs_in, deterministic=True)
                action = int(action)

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            if info["correct"] is not None:
                ep_corrects.append(info["correct"])
            if terminated or truncated:
                break

        if env._seen:
            final_rs = [
                env.learner.retrievability(lbl, env._current_time)
                for lbl in env._seen
            ]
            retentions.append(float(np.mean(final_rs)))
        else:
            retentions.append(0.0)

        rewards.append(ep_reward)
        if ep_corrects:
            corrects.append(float(np.mean(ep_corrects)))

    return {
        "avg_episode_reward":  float(np.mean(rewards)),
        "avg_final_retention": float(np.mean(retentions)),
        "avg_correct_rate":    float(np.mean(corrects)) if corrects else float("nan"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    N_EPISODES = 100
    SEED_BASE  = 7000    # distinct from seeds used during training

    print("Loading environments …")
    env_greedy = _fresh_env(rng_seed=0)
    env_v1     = _fresh_env(rng_seed=0)
    env_v2     = _fresh_env(rng_seed=0)

    print("Loading RL-PPO v1 checkpoint …")
    m_v1, vn_v1 = _load_policy(
        _BACKEND / "results/ppo_srs.zip",
        _BACKEND / "results/ppo_srs_vecnorm.pkl",
        env_v1,
    )

    print("Loading RL-PPO v2 checkpoint …")
    m_v2, vn_v2 = _load_policy(
        _BACKEND / "results/ppo_srs_v2.zip",
        _BACKEND / "results/ppo_srs_v2_vecnorm.pkl",
        env_v2,
    )

    print(f"\nRunning {N_EPISODES} episodes per agent …")

    print("  greedy …")
    res_greedy = _simulate(env_greedy, "greedy", None, N_EPISODES, SEED_BASE)

    print("  RL-PPO v1 (original reward) …")
    res_v1 = _simulate(env_v1, m_v1, vn_v1, N_EPISODES, SEED_BASE)

    print("  RL-PPO v2 (shaped reward) …")
    res_v2 = _simulate(env_v2, m_v2, vn_v2, N_EPISODES, SEED_BASE)

    rows = [
        ("Greedy (REVIEW only)",           res_greedy),
        ("RL-PPO v1 (original reward)",    res_v1),
        ("RL-PPO v2 (shaped reward)",      res_v2),
    ]

    cw = [30, 16, 18, 14]
    print(f"\n{'═'*80}")
    print("  Reward Shaping Comparison  (same reward function, same seeds)")
    print(f"{'═'*80}")
    hdr = ["Agent", "Avg Reward", "Final Retention", "Correct Rate"]
    print("  " + "│".join(f"{h:<{w}}" for h, w in zip(hdr, cw)))
    print("  " + "─" * sum(cw))
    for name, r in rows:
        print("  " + "│".join([
            f"{name:<{cw[0]}}",
            f"{r['avg_episode_reward']:<{cw[1]}.4f}",
            f"{r['avg_final_retention']:<{cw[2]}.4f}",
            f"{r['avg_correct_rate']:<{cw[3]}.4f}",
        ]))
    print(f"{'═'*80}\n")

    out_path = _BACKEND / "results" / "reward_shaping_comparison.json"
    out_path.write_text(json.dumps(
        {"agents": [{"agent": n, **r} for n, r in rows]},
        indent=2,
    ))
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
