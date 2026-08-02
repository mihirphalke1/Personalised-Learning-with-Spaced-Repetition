#!/usr/bin/env python
"""
Component ablation for the proposed GAT + Memory + RL scheduling system.

Three variants run in the same SRSEnv under the shaped reward function:

  Variant 1 — Memory only (no graph, no RL)
      Always take Action.REVIEW.  SRSEnv selects the candidate as the concept
      with the lowest current MemoryModel retrievability, so this is a pure
      greedy memory-based scheduler with no graph or learned policy.

  Variant 2 — Memory + RL, no graph
      PPO v2 policy with the GAT embedding slice (obs[0:64]) zeroed before
      normalisation.  The agent still sees memory features (stability,
      difficulty, R, days-since-review) and cognitive load but no
      graph-structural information.

  Variant 3 — Full system (Memory + GAT + RL)
      PPO v2 policy with the full 69-dimensional observation.

The difference V1 → V2 isolates the RL contribution.
The difference V2 → V3 isolates the graph (GAT) contribution.

Outputs:
  results/ablation_components.csv   — three-row table with % drops
  results/ablation_components.json

Usage (from backend/ with venv active):
    python scripts/run_ablation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from src.reinforcement_learning.environment import SRSEnv, Action, make_env


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

N_EPISODES  = 100
SEED_BASE   = 11_000    # fresh seeds, not used in any prior evaluation

_ENV_KWARGS = dict(
    df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
    graph_path    = str(_BACKEND / "data/processed/concept_graph.pkl"),
    gat_ckpt_path = str(_BACKEND / "results/gat_encoder.pt"),
    learner_path  = str(_BACKEND / "results/simulated_learner.json"),
    load_est_path = str(_BACKEND / "results/cognitive_load_estimator.json"),
    max_steps     = 40,
    warmup_n      = 8,
)


# ─────────────────────────────────────────────────────────────────────────────
# Simulation
# ─────────────────────────────────────────────────────────────────────────────

def _simulate(
    env:        SRSEnv,
    policy,     # "greedy" | (model, vecnorm, mask_gat)
    seed_base:  int,
) -> dict:
    """Run N_EPISODES episodes and return aggregate metrics."""
    rewards, retentions, corrects = [], [], []

    for ep in range(N_EPISODES):
        obs, _ = env.reset(seed=seed_base + ep)
        ep_reward      = 0.0
        ep_corrects: list[int] = []

        for _ in range(env.max_steps):
            if policy == "greedy":
                action = int(Action.REVIEW)
            else:
                model, vn, mask_gat = policy
                obs_in = obs.copy().astype(np.float32)
                if mask_gat:
                    obs_in[:64] = 0.0          # zero GAT embedding slice
                if vn is not None:
                    obs_in = vn.normalize_obs(obs_in)
                action, _ = model.predict(obs_in, deterministic=True)
                action     = int(action)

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
    print("Loading SRSEnv and PPO v2 checkpoint …")
    env = make_env(**_ENV_KWARGS)

    model = PPO.load(
        str(_BACKEND / "results/ppo_srs_v2.zip"),
        env=DummyVecEnv([lambda: env]),
    )
    vn_path = _BACKEND / "results/ppo_srs_v2_vecnorm.pkl"
    vn = None
    if vn_path.exists():
        vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: env]))
        vn.training    = False
        vn.norm_reward = False

    variants = [
        ("Memory only (no graph, no RL)", "greedy",                     SEED_BASE),
        ("Memory + RL (no graph)",        (model, vn, True),            SEED_BASE + 100),
        ("Full system (Memory+GAT+RL)",   (model, vn, False),           SEED_BASE + 200),
    ]

    print(f"Running {N_EPISODES} episodes per variant …\n")
    results = []
    for label, policy, seed_base in variants:
        print(f"  {label} …")
        r = _simulate(env, policy, seed_base)
        results.append((label, r))

    # ── Compute percentage drops relative to full system ─────────────────────
    full_reward = results[2][1]["avg_episode_reward"]
    for _, r in results:
        pct = (r["avg_episode_reward"] - full_reward) / abs(full_reward) * 100.0
        r["reward_pct_vs_full"] = float(pct)

    # ── Print table ───────────────────────────────────────────────────────────
    cw = [32, 14, 18, 14, 16]
    hdr = ["Variant", "Avg Reward", "Final Retention", "Correct Rate", "Reward vs Full"]
    print(f"\n{'═'*98}")
    print("  Component Ablation  (100 episodes × 40 steps/episode, shaped reward)")
    print(f"{'═'*98}")
    print("  " + "│".join(f"{h:<{w}}" for h, w in zip(hdr, cw)))
    print("  " + "─" * sum(cw))
    for label, r in results:
        pct = r["reward_pct_vs_full"]
        pct_str = "baseline" if abs(pct) < 0.01 else f"{pct:+.1f}%"
        print("  " + "│".join([
            f"{label:<{cw[0]}}",
            f"{r['avg_episode_reward']:<{cw[1]}.4f}",
            f"{r['avg_final_retention']:<{cw[2]}.4f}",
            f"{r['avg_correct_rate']:<{cw[3]}.4f}",
            f"{pct_str:<{cw[4]}}",
        ]))
    print(f"{'═'*98}\n")

    # ── Save outputs ──────────────────────────────────────────────────────────
    json_rows = [{"variant": lbl, **r} for lbl, r in results]
    json_path = _BACKEND / "results/ablation_components.json"
    json_path.write_text(json.dumps(json_rows, indent=2))
    print(f"Saved → {json_path}")

    csv_rows = []
    for label, r in results:
        pct = r["reward_pct_vs_full"]
        pct_str = "baseline" if abs(pct) < 0.01 else f"{pct:+.1f}%"
        csv_rows.append({
            "Variant":              label,
            "Avg Episode Reward":   round(r["avg_episode_reward"],  4),
            "Avg Final Retention":  round(r["avg_final_retention"], 4),
            "Avg Correct Rate":     round(r["avg_correct_rate"],    4),
            "Reward vs Full System": pct_str,
        })
    csv_path = _BACKEND / "results/ablation_components.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"Saved → {csv_path}")


if __name__ == "__main__":
    main()
