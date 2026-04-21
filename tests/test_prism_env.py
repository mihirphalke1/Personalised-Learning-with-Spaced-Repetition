from __future__ import annotations

import numpy as np
import pytest
import torch

from prism.envs.prism_env import (
    ACTION_NAMES,
    DEFER,
    END_SESSION,
    INTRODUCE,
    OBS_DIM,
    PRISMEnv,
    REINFORCE_PREREQ,
    REVIEW,
    decode_action,
    encode_action,
)


def test_action_encoding_roundtrip():
    n = 10
    for action_type in (REVIEW, INTRODUCE, REINFORCE_PREREQ, DEFER):
        for cid in range(n):
            a = encode_action(action_type, cid, n)
            at, cid2 = decode_action(a, n)
            assert at == action_type and cid2 == cid
    at, cid = decode_action(n * 5, n)
    assert at == END_SESSION


def test_reset_returns_valid_observation():
    env = PRISMEnv(n_concepts=20, max_steps=10)
    obs, info = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert "goal_concepts" in info


def test_step_returns_valid_transition():
    env = PRISMEnv(n_concepts=20, max_steps=5)
    env.reset(seed=0)
    action = encode_action(REVIEW, 3, 20)
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs.shape == (OBS_DIM,)
    assert np.isfinite(obs).all()
    assert isinstance(reward, float)
    assert info["action_type"] == "review"
    assert info["concept_id"] == 3


def test_truncation_after_max_steps():
    env = PRISMEnv(n_concepts=10, max_steps=3)
    env.reset(seed=1)
    truncated = False
    for i in range(3):
        action = encode_action(REVIEW, i, 10)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    assert truncated is True


def test_end_session_terminates():
    env = PRISMEnv(n_concepts=10, max_steps=10)
    env.reset(seed=2)
    _, _, terminated, truncated, info = env.step(10 * 5)  # END_SESSION
    assert terminated is True
    assert info["action_type"] == "end_session"


def test_action_mask_blocks_introduce_after_use():
    env = PRISMEnv(n_concepts=6, max_steps=10)
    env.reset(seed=3)

    mask_before = env.get_action_mask()
    introduce_cid = 2
    assert mask_before[INTRODUCE * 6 + introduce_cid] is np.True_

    env.step(encode_action(INTRODUCE, introduce_cid, 6))
    mask_after = env.get_action_mask()
    assert mask_after[INTRODUCE * 6 + introduce_cid] is np.False_


def test_action_mask_blocks_reinforce_prereq_when_no_prereqs():
    env = PRISMEnv(n_concepts=6, max_steps=10, graph_edges={2: [0, 1]})
    env.reset(seed=4)
    mask = env.get_action_mask()
    # concept 2 has prereqs
    assert mask[REINFORCE_PREREQ * 6 + 2] is np.True_
    # concept 3 has no prereqs
    assert mask[REINFORCE_PREREQ * 6 + 3] is np.False_


def test_reinforce_prereq_redirects_to_most_urgent_prereq():
    env = PRISMEnv(
        n_concepts=4,
        max_steps=10,
        graph_edges={3: [0, 1]},
        concept_stability_init={i: 1.0 for i in range(4)},
        concept_difficulty={i: 0.5 for i in range(4)},
    )
    env.reset(seed=5)
    # Review concept 0 often so its stability grows (lower urgency)
    for _ in range(3):
        env.step(encode_action(REVIEW, 0, 4))
    # Now reinforce_prereq on 3 should target concept 1 (more urgent)
    _, _, _, _, info = env.step(encode_action(REINFORCE_PREREQ, 3, 4))
    assert info["concept_id"] == 1


def test_defer_does_not_update_memory():
    env = PRISMEnv(n_concepts=4, max_steps=10)
    env.reset(seed=6)
    before_reviews = env._memory.get_state(0).n_reviews
    env.step(encode_action(DEFER, 0, 4))
    after_reviews = env._memory.get_state(0).n_reviews
    assert before_reviews == after_reviews


def test_full_rollout_smoke():
    env = PRISMEnv(n_concepts=20, max_steps=20)
    obs, _ = env.reset(seed=7)
    rng = np.random.RandomState(123)
    done = False
    steps = 0
    while not done and steps < 50:
        mask = env.get_action_mask()
        valid = np.where(mask)[0]
        action = int(rng.choice(valid))
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward)
        done = terminated or truncated
        steps += 1
    assert done
