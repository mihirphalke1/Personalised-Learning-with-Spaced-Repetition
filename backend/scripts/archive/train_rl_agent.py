#!/usr/bin/env python
"""
Train a PPO scheduling agent in the SRS environment and compare it
against SM-2 and HLR baselines using both:

  1. Harness evaluation  — replay-based R-prediction (AUC, MAE, etc.)
  2. Simulation evaluation — head-to-head in the SRSEnv over 100 episodes

Usage (from backend/ with venv active):
    python scripts/train_rl_agent.py

Flags:
    --timesteps N     PPO training steps (default 200_000)
    --max-steps N     Steps per episode in SRS env (default 40)
    --warmup N        Concepts pre-seeded before each episode (default 8)
    --eval-episodes N Episodes for simulation evaluation (default 100)
    --no-harness      Skip harness evaluation (faster)
    --checkpoint PATH Where to save the trained policy (default results/ppo_srs.zip)
    --seed N          Random seed (default 42)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch
import pickle

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from src.reinforcement_learning.environment import SRSEnv, Action, make_env
from src.reinforcement_learning.simulated_learner import SimulatedLearner
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.evaluation.harness import EvaluationHarness, EvalResult
from src.memory.memory_model import MemoryModel
from src.cognitive_load.estimator import CognitiveLoadEstimator


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps",     type=int,  default=200_000)
    p.add_argument("--max-steps",     type=int,  default=40)
    p.add_argument("--warmup",        type=int,  default=8)
    p.add_argument("--eval-episodes", type=int,  default=100)
    p.add_argument("--no-harness",    action="store_true")
    p.add_argument("--checkpoint",    type=Path,
                   default=_BACKEND / "results" / "ppo_srs.zip")
    p.add_argument("--seed",          type=int,  default=42)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Harness wrapper — lets the existing harness evaluate any scheduler
# ─────────────────────────────────────────────────────────────────────────────

class MemoryModelScheduler:
    """Wraps MemoryModel to satisfy the SchedulerProtocol used by the harness.

    Retrievability is computed from the exponential forgetting curve
    R = exp(-ln2·Δ/S), the same formula used internally by every scheduler
    in this pipeline.  This serves as the 'oracle' R-prediction baseline.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._model = MemoryModel.from_interactions(df, fit_history=False)

    def update(self, student_id, concept_label, correct, rt_ms, timestamp) -> None:
        self._model.update(student_id, concept_label, correct, rt_ms, timestamp)

    def retrievability(self, student_id, concept_label, at_time) -> float:
        return self._model.retrievability(student_id, concept_label, at_time)


# ─────────────────────────────────────────────────────────────────────────────
# Simulation evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _run_simulation(
    env:          SRSEnv,
    policy,
    n_episodes:   int,
    agent_name:   str,
    seed_offset:  int = 0,
) -> dict:
    """Run `policy` in `env` for `n_episodes` and return aggregate metrics.

    policy is one of:
      - a trained PPO model (.predict method)
      - 'greedy' — always take Action.REVIEW (action 0)
    """
    total_rewards   = []
    final_retentions = []
    correct_rates   = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + seed_offset)
        ep_reward   = 0.0
        ep_corrects = []

        for _ in range(env.max_steps):
            if policy == "greedy":
                action = int(Action.REVIEW)
            else:
                action, _ = policy.predict(obs, deterministic=True)
                action     = int(action)

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            if info["correct"] is not None:
                ep_corrects.append(info["correct"])
            if terminated or truncated:
                break

        # Final mean R across all seen concepts
        if env._seen:
            final_Rs = [
                env.learner.retrievability(lbl, env._current_time)
                for lbl in env._seen
            ]
            final_retentions.append(float(np.mean(final_Rs)))
        else:
            final_retentions.append(0.0)

        total_rewards.append(ep_reward)
        if ep_corrects:
            correct_rates.append(float(np.mean(ep_corrects)))

    return {
        "agent":              agent_name,
        "avg_episode_reward": float(np.mean(total_rewards)),
        "avg_final_retention": float(np.mean(final_retentions)),
        "avg_correct_rate":   float(np.mean(correct_rates)) if correct_rates else float("nan"),
        "n_episodes":         n_episodes,
    }


def _print_results(
    harness_results: list[EvalResult] | None,
    sim_results:     list[dict],
) -> None:
    cw = 28

    print(f"\n{'═'*80}")
    print("  Scheduler Comparison")
    print(f"{'═'*80}")

    # Harness table
    if harness_results:
        print("\n  ── Replay Harness (R-prediction on fixed test sequences) ──\n")
        headers = ["Metric"] + [r.scheduler_name for r in harness_results]
        rows = [
            ("AUC-ROC",                [f"{r.auc_roc:.4f}"         for r in harness_results]),
            ("MAE",                    [f"{r.mae:.4f}"              for r in harness_results]),
            ("Forgetting rate (R<0.5)",[f"{r.forgetting_rate:.4f}" for r in harness_results]),
            ("Avg R at review",        [f"{r.avg_r_at_review:.4f}" for r in harness_results]),
            ("Test interactions",      [f"{r.n_test_interactions:,}"for r in harness_results]),
        ]
        header_line = "│".join(f"{h:<{cw}}" for h in headers)
        print(f"  {header_line}")
        print(f"  {'─'*cw*len(headers)}")
        for name, vals in rows:
            line = "│".join([f"{name:<{cw}}"] + [f"{v:<{cw}}" for v in vals])
            print(f"  {line}")

    # Simulation table
    print("\n  ── Simulation (agent controls scheduling in SRSEnv) ──\n")
    sim_headers = ["Agent", "Avg Episode Reward", "Avg Final Retention", "Avg Correct Rate"]
    sim_widths  = [22, 20, 22, 18]
    h_line = "│".join(f"{h:<{w}}" for h, w in zip(sim_headers, sim_widths))
    print(f"  {h_line}")
    print(f"  {'─' * sum(sim_widths)}")
    for r in sim_results:
        row = "│".join([
            f"{r['agent']:<22}",
            f"{r['avg_episode_reward']:<20.4f}",
            f"{r['avg_final_retention']:<22.4f}",
            f"{r['avg_correct_rate']:<18.4f}",
        ])
        print(f"  {row}")

    print(f"\n{'═'*80}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger()

    # ── Load artefacts ───────────────────────────────────────────────────────
    log.info("Loading data and artefacts …")
    df = pd.read_csv(_BACKEND / "data" / "processed" / "assistments_interactions.csv")

    graph_path    = _BACKEND / "data"    / "processed" / "concept_graph.pkl"
    gat_path      = _BACKEND / "results" / "gat_encoder.pt"
    learner_path  = _BACKEND / "results" / "simulated_learner.json"
    load_est_path = _BACKEND / "results" / "cognitive_load_estimator.json"

    # ── Build / train PPO agent ──────────────────────────────────────────────
    ckpt_path = Path(args.checkpoint)

    if ckpt_path.exists():
        log.info("Loading existing checkpoint from %s", ckpt_path)
        env_for_load = make_env(
            df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
            graph_path    = str(graph_path),
            gat_ckpt_path = str(gat_path),
            learner_path  = str(learner_path),
            load_est_path = str(load_est_path),
            max_steps     = args.max_steps,
            warmup_n      = args.warmup,
            rng_seed      = args.seed,
        )
        model = PPO.load(ckpt_path, env=DummyVecEnv([lambda: env_for_load]))
        log.info("Checkpoint loaded.")
    else:
        log.info("Building SRS training environment …")

        def _make_single_env():
            return make_env(
                df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
                graph_path    = str(graph_path),
                gat_ckpt_path = str(gat_path),
                learner_path  = str(learner_path),
                load_est_path = str(load_est_path),
                max_steps     = args.max_steps,
                warmup_n      = args.warmup,
                rng_seed      = args.seed,
            )

        vec_env = DummyVecEnv([_make_single_env])
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        model = PPO(
            policy          = "MlpPolicy",
            env             = vec_env,
            n_steps         = 512,
            batch_size      = 64,
            n_epochs        = 10,
            gamma           = 0.99,
            gae_lambda      = 0.95,
            learning_rate   = 3e-4,
            ent_coef        = 0.01,
            vf_coef         = 0.5,
            max_grad_norm   = 0.5,
            policy_kwargs   = dict(net_arch=[256, 256]),
            verbose         = 1,
            seed            = args.seed,
        )

        log.info("Training PPO for %d timesteps …", args.timesteps)
        t0 = time.time()
        model.learn(total_timesteps=args.timesteps)
        elapsed = time.time() - t0
        log.info("Training complete in %.1f seconds.", elapsed)

        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(ckpt_path))
        # Also save VecNormalize stats alongside the model
        vec_env.save(str(ckpt_path).replace(".zip", "_vecnorm.pkl"))
        log.info("Checkpoint saved to %s", ckpt_path)

    # ── Simulation evaluation ────────────────────────────────────────────────
    log.info("Running simulation evaluation (%d episodes each) …", args.eval_episodes)

    def _fresh_eval_env(seed_offset: int = 0) -> SRSEnv:
        return make_env(
            df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
            graph_path    = str(graph_path),
            gat_ckpt_path = str(gat_path),
            learner_path  = str(learner_path),
            load_est_path = str(load_est_path),
            max_steps     = args.max_steps,
            warmup_n      = args.warmup,
            rng_seed      = seed_offset,
        )

    sim_results = []

    # Greedy baseline (always REVIEW the most urgent concept)
    log.info("  Greedy baseline …")
    greedy_env = _fresh_eval_env(seed_offset=1000)
    sim_results.append(
        _run_simulation(greedy_env, "greedy", args.eval_episodes, "Greedy (REVIEW only)", seed_offset=1000)
    )

    # PPO agent — wrap single env for prediction
    log.info("  RL-PPO agent …")
    rl_env = _fresh_eval_env(seed_offset=2000)

    # Handle VecNormalize: if saved, load norm stats; otherwise predict on raw obs
    vecnorm_path = str(ckpt_path).replace(".zip", "_vecnorm.pkl")
    if Path(vecnorm_path).exists():
        # Wrap eval env with saved normalisation stats (eval mode, no update)
        rl_vec = VecNormalize.load(vecnorm_path, DummyVecEnv([lambda: rl_env]))
        rl_vec.training  = False
        rl_vec.norm_reward = False

        class _VecWrapper:
            """Thin wrapper so _run_simulation can use .predict like a policy."""
            def __init__(self, m, v): self.m = m; self.v = v
            def predict(self, obs, deterministic=True):
                norm_obs = self.v.normalize_obs(obs)
                return self.m.predict(norm_obs, deterministic=deterministic)

        rl_policy = _VecWrapper(model, rl_vec)
    else:
        rl_policy = model

    sim_results.append(
        _run_simulation(rl_env, rl_policy, args.eval_episodes, "RL-PPO", seed_offset=2000)
    )

    # ── Harness evaluation ───────────────────────────────────────────────────
    harness_results = None
    if not args.no_harness:
        log.info("Running replay harness …")
        students = np.sort(df["student_id"].unique())
        n_train  = max(1, int(len(students) * 0.8))
        train_students = set(students[:n_train])
        train_df = df[df["student_id"].isin(train_students)].copy()

        # SM-2
        log.info("  SM-2 harness …")
        sm2_model = MemoryModel.from_interactions(df, fit_history=False)
        sm2 = SM2Scheduler.from_concept_stats(sm2_model._stats)
        sm2_res = EvaluationHarness(sm2, "SM-2").evaluate(df, warmup_frac=0.8)

        # HLR
        log.info("  HLR harness …")
        hlr     = HLRScheduler.fit(train_df)
        hlr_res = EvaluationHarness(hlr, "HLR").evaluate(df, warmup_frac=0.8)

        # MemoryModel oracle
        log.info("  MemModel harness …")
        mm = MemoryModelScheduler(df)
        mm_res = EvaluationHarness(mm, "MemModel").evaluate(df, warmup_frac=0.8)

        harness_results = [sm2_res, hlr_res, mm_res]

    # ── Print combined table ─────────────────────────────────────────────────
    _print_results(harness_results, sim_results)

    # Save sim results
    out_path = _BACKEND / "results" / "rl_comparison.json"
    out_path.write_text(json.dumps({
        "harness": [
            {k: (v if not (isinstance(v, float) and v != v) else None)
             for k, v in vars(r).items()}
            for r in (harness_results or [])
        ],
        "simulation": sim_results,
    }, indent=2))
    log.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
