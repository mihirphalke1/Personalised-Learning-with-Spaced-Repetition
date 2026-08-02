#!/usr/bin/env python
"""
Verification script for GMT-SRS: Graph-Memory Transfer Scheduler.

Runs 10 episodes and for each step prints:
  - The concept chosen by GMT-SRS (utility-maximising)
  - The concept that argmin-R (greedy baseline) would have chosen
  - Whether they differ, and how much transfer gain contributed

Summary at the end: fraction of steps where GMT-SRS chose a concept that is
NOT the argmin-R choice, and average transfer gain fraction of total utility.

Usage (from backend/ with venv active):
    python scripts/verify_gmt_srs.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch

from src.memory.memory_model import MemoryModel, MemoryParams
from src.baselines.gmt_srs import GMTScheduler
from src.reinforcement_learning.simulated_learner import SimulatedLearner
from src.cognitive_load.estimator import CognitiveLoadEstimator


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

N_EPISODES = 10
WARMUP_N   = 8
MAX_STEPS  = 20          # shorter for readable output
SEED_BASE  = 42_000
_T0        = datetime(2024, 3, 1, 9, 0, tzinfo=timezone.utc)


def _ts(day: int) -> datetime:
    return _T0 + timedelta(days=day)


# ─────────────────────────────────────────────────────────────────────────────
# Load artefacts
# ─────────────────────────────────────────────────────────────────────────────

def load_artefacts():
    df = pd.read_csv(_BACKEND / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    learner   = SimulatedLearner.load(str(_BACKEND / "results/simulated_learner.json"))
    load_est  = CognitiveLoadEstimator.load(str(_BACKEND / "results/cognitive_load_estimator.json"))

    ckpt         = torch.load(_BACKEND / "results/gat_encoder.pt", map_location="cpu", weights_only=False)
    embeddings   = ckpt["embeddings"].numpy()
    node_labels  = list(ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}

    # Build a fresh MemoryModel (no pre-fitted history — we simulate from scratch)
    from src.memory.memory_model import _build_concept_stats
    concept_stats = _build_concept_stats(df)
    memory_model  = MemoryModel(concept_stats, MemoryParams(transfer_lambda=0.3))

    sched = GMTScheduler(memory_model, embeddings, label_to_idx, transfer_lambda=0.3)

    all_labels = list(concept_stats.keys())
    return sched, learner, load_est, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# Simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_episodes(sched: GMTScheduler, learner, load_est, all_labels):
    diverge_count = 0     # steps where GMT ≠ argmin-R
    total_steps   = 0
    transfer_fracs: list[float] = []
    ep_retentions: list[float] = []
    ep_rewards:    list[float] = []

    for ep in range(N_EPISODES):
        student_id = SEED_BASE + ep
        ep_rng     = np.random.default_rng(SEED_BASE + ep)
        learner.reset(student_id=student_id)
        learner.rng = np.random.default_rng(SEED_BASE + ep + 100_000)
        load_est.reset()
        seen: list[str] = []

        print(f"\n{'═'*90}")
        print(f"  Episode {ep+1}  (student_id={student_id})")
        print(f"{'═'*90}")

        # Warmup
        warmup_labels = ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        for i, label in enumerate(warmup_labels):
            t    = _ts(-(WARMUP_N - i))
            resp = learner.respond(label, t)
            sched.update(student_id, label, resp.correct, resp.rt_ms, t)
            seen.append(label)

        print(f"  Warmup: {', '.join(seen)}\n")
        hdr = (f"  {'Step':>4}  {'GMT-SRS choice':<30}  {'argmin-R choice':<30}  "
               f"{'Direct':>8}  {'Transfer':>10}  {'Total U':>8}  {'Diff?':>6}")
        print(hdr)
        print(f"  {'─'*len(hdr.strip())}")

        current_time = _T0
        ep_reward    = 0.0

        for step in range(MAX_STEPS):
            # GMT-SRS selects by max utility
            gmt_choice, utilities = sched.select(student_id, seen, current_time)

            # argmin-R baseline would choose:
            rs          = {l: sched.retrievability(student_id, l, current_time) for l in seen}
            greedy_choice = min(rs, key=rs.get)

            # Decompose utility for the GMT choice
            gmt_state   = sched.memory.get_state(student_id, gmt_choice)
            r_gmt       = rs[gmt_choice]
            p_correct   = 1.0 - gmt_state.difficulty
            direct_u    = (1.0 - r_gmt) * p_correct
            total_u     = utilities[gmt_choice]
            transfer_u  = total_u - direct_u
            tfrac       = transfer_u / max(total_u, 1e-9)

            diverged = (gmt_choice != greedy_choice)
            if diverged:
                diverge_count += 1

            print(
                f"  {step+1:>4}  {gmt_choice:<30}  {greedy_choice:<30}  "
                f"{direct_u:>8.4f}  {transfer_u:>10.4f}  {total_u:>8.4f}  "
                f"{'*** YES' if diverged else '      ':>6}"
            )

            transfer_fracs.append(tfrac)
            total_steps += 1

            # Execute review (use GMT choice)
            resp       = learner.respond(gmt_choice, current_time)
            load       = float(load_est.observe(gmt_choice, resp.rt_ms, resp.correct))
            r_before   = learner.retrievability(gmt_choice, current_time)
            ret_gain   = (1.0 - r_before) * resp.correct
            reward     = ret_gain - 0.3 * load
            sched.update(student_id, gmt_choice, resp.correct, resp.rt_ms, current_time)

            current_time += timedelta(days=1)

            if step == MAX_STEPS - 1:
                final_rs = [learner.retrievability(l, current_time) for l in seen]
                reward  += 5.0 * float(np.mean(final_rs))

            ep_reward += reward

        final_rs = [learner.retrievability(l, current_time) for l in seen]
        ep_retentions.append(float(np.mean(final_rs)))
        ep_rewards.append(ep_reward)

        print(f"\n  → Episode reward: {ep_reward:.3f}   Final mean R: {np.mean(final_rs):.4f}")

    return {
        "diverge_fraction":       diverge_count / max(total_steps, 1),
        "avg_transfer_frac":      float(np.mean(transfer_fracs)),
        "avg_final_retention":    float(np.mean(ep_retentions)),
        "avg_episode_reward":     float(np.mean(ep_rewards)),
        "n_steps_total":          total_steps,
        "n_diverge":              diverge_count,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Loading artefacts …")
    sched, learner, load_est, all_labels = load_artefacts()
    print(f"  {len(all_labels)} concept labels,  λ = {sched.transfer_lambda}\n")

    stats = run_episodes(sched, learner, load_est, all_labels)

    print(f"\n{'═'*60}")
    print("  GMT-SRS Verification Summary")
    print(f"{'═'*60}")
    print(f"  Episodes:            {N_EPISODES}")
    print(f"  Steps per episode:   {MAX_STEPS}")
    print(f"  Total steps:         {stats['n_steps_total']}")
    print(f"  Steps where GMT ≠ argmin-R:  {stats['n_diverge']}  "
          f"({stats['diverge_fraction']*100:.1f}%)")
    print(f"  Avg transfer fraction of utility:  "
          f"{stats['avg_transfer_frac']*100:.1f}%")
    print(f"  Avg final retention: {stats['avg_final_retention']:.4f}")
    print(f"  Avg episode reward:  {stats['avg_episode_reward']:.3f}")
    print(f"{'═'*60}\n")

    if stats['diverge_fraction'] > 0.05:
        print("✓ GMT-SRS is actively diverging from argmin-R on "
              f"{stats['diverge_fraction']*100:.1f}% of steps, "
              "confirming graph-aware selection is active.")
    else:
        print("⚠ GMT-SRS rarely diverges from argmin-R. "
              "This is expected when the graph has low similarity variance "
              "or the pool is small.")


if __name__ == "__main__":
    main()
