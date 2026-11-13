"""
Shared simulation protocol for v5 experiments (factorial ablation, robustness
grid).

This uses the v4 warmup, reward, and paired episode seeds. The learner RNG is
now set before reset so ACT-R ability draws are reproducible; this corrects
the earlier F3 results. Episode index i uses ep_rng seed SEED_BASE+i and
learner rng seed SEED_BASE+i+100_000 regardless of scheduler.

Not a CLI script; imported by run_ablation_factorial.py / run_robustness_grid.py.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd
import torch

from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.gmt_srs import GMTScheduler
from src.cognitive_load.estimator import CognitiveLoadEstimator
from src.reinforcement_learning.simulated_learner import SimulatedLearner

log = logging.getLogger(__name__)

# ── Constants (identical to run_evaluation_v4.py) ────────────────────────────

WARMUP_N   = 8
MAX_STEPS  = 40
N_EPISODES = 100
SEED_BASE  = 20_000

T0 = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)

TERMINAL_COEF    = 5.0
OVER_R_THRESHOLD = 0.85
OVER_R_PENALTY   = -0.1

SPACING_K       = 3
SPACING_PENALTY = 0.3


# ── Artifact loading ─────────────────────────────────────────────────────────

def load_artifacts(backend: Path = _BACKEND):
    """Load interactions, concept stats, GAT embeddings, and load estimator."""
    df = pd.read_csv(backend / "data/processed/assistments_interactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    concept_stats = _build_concept_stats(df)
    all_labels    = list(concept_stats.keys())

    ckpt         = torch.load(backend / "results/gat_encoder.pt",
                              map_location="cpu", weights_only=False)
    embeddings   = ckpt["embeddings"].numpy()
    node_labels  = list(ckpt["node_labels"])
    label_to_idx = {lbl: i for i, lbl in enumerate(node_labels)}

    load_est = CognitiveLoadEstimator.load(
        str(backend / "results/cognitive_load_estimator.json")
    )
    return df, concept_stats, all_labels, embeddings, label_to_idx, load_est


def make_learner(
    df:                pd.DataFrame,
    learner_lambda:    float,
    embeddings:        np.ndarray | None,
    label_to_idx:      dict[str, int] | None,
    direction_weights: np.ndarray | None = None,
    backend:           Path = _BACKEND,
) -> SimulatedLearner:
    """Build a SimulatedLearner whose *true physics* uses learner_lambda and
    the given (possibly perturbed) embeddings.  embeddings=None or
    learner_lambda=0 → no transfer in the learner."""
    learner = SimulatedLearner.load(
        str(backend / "results/simulated_learner.json"),
        df=df,
        memory_params=MemoryParams(transfer_lambda=learner_lambda),
    )
    if embeddings is not None and learner_lambda > 0.0:
        learner.attach_transfer_graph(embeddings, label_to_idx,
                                      direction_weights=direction_weights)
    return learner


def fresh_gmt(
    concept_stats: dict,
    embeddings:    np.ndarray,
    label_to_idx:  dict[str, int],
    transfer_lambda:  float = 0.3,
    random_attention: bool  = False,
    rng_seed:         int   = 99,
    spacing_k:        int   = SPACING_K,
    spacing_penalty:  float = SPACING_PENALTY,
) -> GMTScheduler:
    """Identical to run_evaluation_v4._fresh_gmt (rng_seed=99 for random attention)."""
    mm = MemoryModel(concept_stats, MemoryParams(transfer_lambda=transfer_lambda))
    if random_attention:
        rng = np.random.default_rng(rng_seed)
        emb = rng.standard_normal(embeddings.shape).astype(np.float32)
        nrm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / (nrm + 1e-9)
        return GMTScheduler(mm, emb, label_to_idx,
                            transfer_lambda=transfer_lambda,
                            spacing_k=spacing_k, spacing_penalty=spacing_penalty)
    return GMTScheduler(mm, embeddings, label_to_idx,
                        transfer_lambda=transfer_lambda,
                        spacing_k=spacing_k, spacing_penalty=spacing_penalty)


# ── Simulation loop (identical to run_evaluation_v4._run_sim) ────────────────

def run_sim(
    sched,
    learner:    SimulatedLearner,
    load_est:   CognitiveLoadEstimator,
    all_labels: list[str],
    sched_seed: int,
    n_episodes: int | None = None,
    seed_base:  int | None = None,
) -> tuple[dict, list[float]]:
    """Run paired episodes with explicit control over replicate count and seed.

    Defaults use 100 episodes and SEED_BASE=20_000. Setting the learner RNG
    before reset makes ACT-R ability draws reproducible across runs.
    """
    n_ep = N_EPISODES if n_episodes is None else int(n_episodes)
    base = SEED_BASE if seed_base is None else int(seed_base)
    has_select = hasattr(sched, "select") and callable(sched.select)
    rewards, retentions, corrects = [], [], []

    for ep in range(n_ep):
        student_id = sched_seed * 10_000 + ep
        ep_rng     = np.random.default_rng(base + ep)
        learner.rng = np.random.default_rng(base + ep + 100_000)
        learner.reset(student_id=student_id)
        load_est.reset()
        seen: list[str] = []

        for i, label in enumerate(
            ep_rng.choice(all_labels, size=WARMUP_N, replace=False).tolist()
        ):
            t    = T0 + timedelta(days=-(WARMUP_N - i))
            resp = learner.respond(label, t)
            sched.update(student_id, label, resp.correct, resp.rt_ms, t)
            seen.append(label)

        current_time = T0
        ep_reward    = 0.0
        ep_corrects: list[int] = []

        for step in range(MAX_STEPS):
            if has_select:
                concept, _ = sched.select(student_id, seen, current_time)
            else:
                rs      = {l: sched.retrievability(student_id, l, current_time)
                           for l in seen}
                concept = min(rs, key=rs.get)

            r_before = learner.retrievability(concept, current_time)
            resp     = learner.respond(concept, current_time)

            load         = float(load_est.observe(concept, resp.rt_ms, resp.correct))
            ret_gain     = (1.0 - r_before) * resp.correct
            load_penalty = 0.3 * load
            over_review  = OVER_R_PENALTY if r_before > OVER_R_THRESHOLD else 0.0
            reward       = ret_gain - load_penalty + over_review

            step_time     = current_time
            current_time += timedelta(days=1)

            if step == MAX_STEPS - 1:
                final_rs = [learner.retrievability(l, current_time) for l in seen]
                reward  += TERMINAL_COEF * float(np.mean(final_rs))

            sched.update(student_id, concept, resp.correct, resp.rt_ms, step_time)
            ep_reward += reward
            ep_corrects.append(resp.correct)

        final_rs = [learner.retrievability(l, current_time) for l in seen]
        retentions.append(float(np.mean(final_rs)))
        rewards.append(ep_reward)
        if ep_corrects:
            corrects.append(float(np.mean(ep_corrects)))

    return {
        "avg_episode_reward":  float(np.mean(rewards)),
        "avg_final_retention": float(np.mean(retentions)),
        "avg_correct_rate":    float(np.mean(corrects)) if corrects else float("nan"),
    }, retentions
