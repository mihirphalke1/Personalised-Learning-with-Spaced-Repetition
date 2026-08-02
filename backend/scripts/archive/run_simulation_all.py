#!/usr/bin/env python
"""
Evaluate all six scheduling methods in the same SRS simulation environment.

Each baseline (SM-2, HLR, DKVMN, DKT, KARL) controls scheduling by selecting
the concept with its lowest predicted retrievability from the seen pool at each
step.  The proposed RL-PPO v2 agent operates through the SRSEnv action space.

Episode structure (identical for all methods):
  - warmup_n = 8 random concepts pre-seeded on days −8 … −1
  - max_steps = 40 daily review slots
  - Reward: (1−R_before)·correct − 0.3·load + over_review_penalty
            + 5.0·mean_R_final at final step  (shaped reward, same as training)

Outputs:
  results/simulation_all_methods.json   — per-method metrics
  results/simulation_all_methods.csv    — paper-ready table

Usage (from backend/ with venv active):
    python scripts/run_simulation_all.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from src.memory.memory_model import MemoryModel
from src.baselines.sm2 import SM2Scheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.dkvmn import train_dkvmn, DKVMNScheduler
from src.baselines.dkt import train_dkt, DKTScheduler
from src.baselines.karl import KARLScheduler
from src.cognitive_load.estimator import CognitiveLoadEstimator
from src.reinforcement_learning.environment import SRSEnv, Action, make_env
from src.reinforcement_learning.simulated_learner import SimulatedLearner


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_T0          = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
WARMUP_N     = 8
MAX_STEPS    = 40
N_EPISODES   = 100
SEED_BASE    = 9000        # distinct from training and prior eval seeds

# Reward shaping — must match environment.py values
_TERMINAL_COEF     = 5.0
_OVER_R_THRESHOLD  = 0.85
_OVER_R_PENALTY    = -0.1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger()


# ─────────────────────────────────────────────────────────────────────────────
# Simulation loop for baseline schedulers
# ─────────────────────────────────────────────────────────────────────────────

def _run_sched_sim(
    sched,
    learner:    SimulatedLearner,
    load_est:   CognitiveLoadEstimator,
    all_labels: list[str],
    sched_seed: int,
) -> dict:
    """Run `sched` for N_EPISODES episodes, returning aggregate metrics.

    At each step the scheduler selects the seen concept with its lowest
    predicted retrievability.  The true learner responds and the true R
    is used for the reward, so the scheduler controls selection but the
    simulated learner governs outcomes.
    """
    rewards, retentions, corrects = [], [], []

    for ep in range(N_EPISODES):
        student_id = sched_seed * 10_000 + ep

        # Reproducible RNG per (scheduler, episode)
        ep_rng = np.random.default_rng(SEED_BASE + ep)
        learner.reset(student_id=student_id)
        learner.rng = np.random.default_rng(SEED_BASE + ep + 100_000)
        load_est.reset()
        seen: set[str] = set()

        # ── Warmup: present warmup_n random concepts before episode start ──
        warmup_labels = ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        for i, label in enumerate(warmup_labels):
            t = _T0 + timedelta(days=-(WARMUP_N - i))
            resp = learner.respond(label, t)
            sched.update(student_id, label, resp.correct, resp.rt_ms, t)
            seen.add(label)

        # ── Episode ───────────────────────────────────────────────────────
        current_time   = _T0
        ep_reward      = 0.0
        ep_corrects: list[int] = []

        for step in range(MAX_STEPS):
            # Scheduler selects: lowest predicted R from seen pool
            rs      = {l: sched.retrievability(student_id, l, current_time) for l in seen}
            concept = min(rs, key=rs.get)

            # True R (from learner's MemoryModel)
            r_before = learner.retrievability(concept, current_time)
            resp     = learner.respond(concept, current_time)

            # Shaped reward (same formula as environment.py)
            load           = float(load_est.observe(concept, resp.rt_ms, resp.correct))
            retention_gain = (1.0 - r_before) * resp.correct
            load_penalty   = 0.3 * load
            over_review    = _OVER_R_PENALTY if r_before > _OVER_R_THRESHOLD else 0.0
            reward         = retention_gain - load_penalty + over_review

            step_time     = current_time
            current_time += timedelta(days=1)

            # Terminal retention bonus at last step (time already advanced)
            if step == MAX_STEPS - 1:
                final_rs = [learner.retrievability(l, current_time) for l in seen]
                reward  += _TERMINAL_COEF * float(np.mean(final_rs))

            sched.update(student_id, concept, resp.correct, resp.rt_ms, step_time)

            ep_reward += reward
            ep_corrects.append(resp.correct)

        # Final mean R at end of episode (after last time advance)
        final_rs = [learner.retrievability(l, current_time) for l in seen]
        retentions.append(float(np.mean(final_rs)))
        rewards.append(ep_reward)
        if ep_corrects:
            corrects.append(float(np.mean(ep_corrects)))

    return {
        "avg_episode_reward":  float(np.mean(rewards)),
        "avg_final_retention": float(np.mean(retentions)),
        "avg_correct_rate":    float(np.mean(corrects)) if corrects else float("nan"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Simulation loop for RL agent (uses SRSEnv)
# ─────────────────────────────────────────────────────────────────────────────

def _run_rl_sim(
    env:   SRSEnv,
    model,
    vn,
    seed_base: int,
) -> dict:
    """Run the PPO policy in SRSEnv for N_EPISODES episodes."""
    rewards, retentions, corrects = [], [], []

    for ep in range(N_EPISODES):
        obs, _ = env.reset(seed=seed_base + ep)
        ep_reward      = 0.0
        ep_corrects: list[int] = []

        for _ in range(env.max_steps):
            obs_in = obs.copy().astype(np.float32)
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
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pick_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _print_table(rows: list[tuple[str, str, dict]]) -> None:
    cw = [28, 14, 16, 18, 14]
    hdr = ["Method", "Group", "Avg Reward", "Final Retention", "Correct Rate"]
    print(f"\n{'═'*96}")
    print("  Unified Simulation Results  (100 episodes × 40 steps/episode)")
    print(f"{'═'*96}")
    print("  " + "│".join(f"{h:<{w}}" for h, w in zip(hdr, cw)))
    print("  " + "─" * sum(cw))
    for name, group, r in rows:
        print("  " + "│".join([
            f"{name:<{cw[0]}}",
            f"{group:<{cw[1]}}",
            f"{r['avg_episode_reward']:<{cw[2]}.4f}",
            f"{r['avg_final_retention']:<{cw[3]}.4f}",
            f"{r['avg_correct_rate']:<{cw[4]}.4f}",
        ]))
    print(f"{'═'*96}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── Load shared artefacts ────────────────────────────────────────────────
    log.info("Loading artefacts …")
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")

    students     = np.sort(df["student_id"].unique())
    n_train      = max(1, int(len(students) * 0.8))
    train_df     = df[df["student_id"].isin(set(students[:n_train]))].copy()

    gat_ckpt     = torch.load(
        _BACKEND / "results/gat_encoder.pt", map_location="cpu", weights_only=False
    )
    all_labels   = list(gat_ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}

    learner   = SimulatedLearner.load(
        _BACKEND / "results/simulated_learner.json", df=df, rng_seed=42
    )
    load_est  = CognitiveLoadEstimator.load(_BACKEND / "results/cognitive_load_estimator.json")
    mm        = MemoryModel.from_interactions(df, fit_history=False)

    train_dev = _pick_device()
    cpu       = torch.device("cpu")

    # ── Build / train baseline schedulers ───────────────────────────────────
    log.info("Building SM-2 scheduler …")
    sm2 = SM2Scheduler.from_concept_stats(mm._stats)

    log.info("Fitting HLR scheduler …")
    hlr = HLRScheduler.fit(train_df)

    # DKVMN — train on MPS, switch to CPU for sequential inference
    dkvmn_ckpt = _BACKEND / "results/dkvmn_sim.pt"
    if dkvmn_ckpt.exists():
        log.info("Loading DKVMN checkpoint from %s …", dkvmn_ckpt)
        from src.baselines.dkvmn import DKVMN as _DKVMN
        dkvmn_model = _DKVMN(num_c=101, dim_s=50, size_m=20, dropout=0.2,
                              emb_type="qid").to(cpu)
        dkvmn_model.load_state_dict(torch.load(dkvmn_ckpt, map_location=cpu))
        dkvmn_model.eval()
    else:
        log.info("Training DKVMN (20 epochs) on %s …", train_dev)
        t0 = time.time()
        dkvmn_model = train_dkvmn(train_df, label_to_idx, device=train_dev)
        dkvmn_model = dkvmn_model.cpu()
        torch.save(dkvmn_model.state_dict(), dkvmn_ckpt)
        log.info("  Done in %.1f s  →  %s", time.time() - t0, dkvmn_ckpt)
    dkvmn_sched = DKVMNScheduler(dkvmn_model, label_to_idx, device=cpu)

    # DKT — same pattern
    dkt_ckpt = _BACKEND / "results/dkt_sim.pt"
    if dkt_ckpt.exists():
        log.info("Loading DKT checkpoint from %s …", dkt_ckpt)
        from src.baselines.dkt import DKTModel as _DKTModel
        dkt_model = _DKTModel(n_concepts=101, hidden_dim=128, dropout=0.2).to(cpu)
        dkt_model.load_state_dict(torch.load(dkt_ckpt, map_location=cpu))
        dkt_model.eval()
    else:
        log.info("Training DKT/DRL-SRS (20 epochs) on %s …", train_dev)
        t0 = time.time()
        dkt_model = train_dkt(train_df, label_to_idx, device=train_dev)
        dkt_model  = dkt_model.cpu()
        torch.save(dkt_model.state_dict(), dkt_ckpt)
        log.info("  Done in %.1f s  →  %s", time.time() - t0, dkt_ckpt)
    dkt_sched = DKTScheduler(dkt_model, label_to_idx, device=cpu)

    log.info("Building KARL scheduler (encodes concept labels) …")
    karl = KARLScheduler.build(df)

    # ── Load RL-PPO v2 checkpoint ────────────────────────────────────────────
    log.info("Loading RL-PPO v2 checkpoint …")
    rl_env = make_env(
        df_path       = str(_BACKEND / "data/processed/assistments_interactions.csv"),
        graph_path    = str(_BACKEND / "data/processed/concept_graph.pkl"),
        gat_ckpt_path = str(_BACKEND / "results/gat_encoder.pt"),
        learner_path  = str(_BACKEND / "results/simulated_learner.json"),
        load_est_path = str(_BACKEND / "results/cognitive_load_estimator.json"),
        max_steps     = MAX_STEPS,
        warmup_n      = WARMUP_N,
    )
    rl_model = PPO.load(
        str(_BACKEND / "results/ppo_srs_v2.zip"),
        env=DummyVecEnv([lambda: rl_env]),
    )
    vn_path = _BACKEND / "results/ppo_srs_v2_vecnorm.pkl"
    rl_vn   = None
    if vn_path.exists():
        rl_vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: rl_env]))
        rl_vn.training    = False
        rl_vn.norm_reward = False

    # ── Run simulations ──────────────────────────────────────────────────────
    log.info("Running %d episodes per method …", N_EPISODES)

    results: list[tuple[str, str, dict]] = []

    def _run(label: str, group: str, sched, sched_seed: int) -> None:
        log.info("  %s …", label)
        r = _run_sched_sim(sched, learner, load_est, all_labels, sched_seed)
        results.append((label, group, r))

    _run("SM-2",           "Classical",    sm2,         sched_seed=1)
    _run("HLR",            "Classical",    hlr,         sched_seed=2)
    _run("DKVMN",          "Deep",         dkvmn_sched, sched_seed=3)
    _run("DKT/DRL-SRS",    "Deep",         dkt_sched,   sched_seed=4)
    _run("KARL",           "Deep/Retrieval", karl,      sched_seed=5)

    log.info("  Proposed (RL-PPO v2) …")
    rl_result = _run_rl_sim(rl_env, rl_model, rl_vn, seed_base=SEED_BASE)
    results.append(("Proposed (GAT+Mem+RL)", "Proposed", rl_result))

    # ── Print and save ───────────────────────────────────────────────────────
    _print_table(results)

    json_path = _BACKEND / "results/simulation_all_methods.json"
    json_path.write_text(json.dumps(
        [{"method": n, "group": g, **r} for n, g, r in results],
        indent=2,
    ))
    log.info("Saved JSON → %s", json_path)

    csv_rows = []
    for name, group, r in results:
        csv_rows.append({
            "Method":                name,
            "Group":                 group,
            "Avg Episode Reward":    round(r["avg_episode_reward"],  4),
            "Avg Final Retention":   round(r["avg_final_retention"], 4),
            "Avg Correct Rate":      round(r["avg_correct_rate"],    4),
        })
    csv_path = _BACKEND / "results/simulation_all_methods.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    log.info("Saved CSV  → %s", csv_path)


if __name__ == "__main__":
    main()
