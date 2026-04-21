from __future__ import annotations

import json
from pathlib import Path

from prism.evaluation.evaluate import EvaluationConfig, evaluate_all


def test_evaluate_all_produces_expected_schedulers(tmp_path: Path):
    cfg = EvaluationConfig(
        n_learners=3,
        n_concepts=10,
        max_steps=6,
        seed=0,
        results_dir=str(tmp_path),
    )
    summary = evaluate_all(cfg=cfg, prism_checkpoint=None)

    json_path = tmp_path / "eval_summary.json"
    csv_path = tmp_path / "eval_summary.csv"
    assert json_path.exists() and csv_path.exists()

    names = {r["name"] for r in summary["results"]}
    assert {"sm2", "fsrs", "hlr", "random"}.issubset(names)

    for r in summary["results"]:
        for key in (
            "retention_7d",
            "retention_30d",
            "retention_90d",
            "efficiency",
            "cognitive_load",
            "goal_alignment",
            "mean_reward",
            "n_episodes",
        ):
            assert key in r
        assert 0.0 <= r["retention_7d"] <= 1.0
        assert 0.0 <= r["cognitive_load"] <= 1.0
        assert r["n_episodes"] == 3


def test_evaluate_with_prism_checkpoint(tmp_path: Path):
    import torch

    from prism.envs.prism_env import OBS_DIM, PRISMEnv
    from prism.models.policy_network import PRISMActorCritic

    # Train a single-step checkpoint just to exercise the loading path.
    env = PRISMEnv(n_concepts=8, max_steps=5)
    policy = PRISMActorCritic(obs_dim=OBS_DIM, n_actions=env.action_space.n)
    ck = tmp_path / "prism.pt"
    torch.save(policy.state_dict(), ck)

    cfg = EvaluationConfig(
        n_learners=2,
        n_concepts=8,
        max_steps=5,
        seed=1,
        results_dir=str(tmp_path),
    )
    summary = evaluate_all(cfg=cfg, prism_checkpoint=ck)
    names = {r["name"] for r in summary["results"]}
    assert "prism" in names
