from __future__ import annotations

import pytest
import torch

from prism.models.policy_network import PRISMActorCritic


def test_actor_critic_forward_shapes():
    policy = PRISMActorCritic(obs_dim=128, n_actions=20)
    obs = torch.randn(4, 128)
    dist, value = policy(obs)
    assert value.shape == (4,)
    action = dist.sample()
    assert action.shape == (4,)
    logp = dist.log_prob(action)
    assert logp.shape == (4,)


def test_action_mask_forces_zero_probability_on_masked_actions():
    policy = PRISMActorCritic(obs_dim=32, n_actions=6)
    obs = torch.randn(2, 32)
    mask = torch.tensor(
        [[True, True, False, False, True, True],
         [True, False, False, False, True, True]],
        dtype=torch.bool,
    )
    dist, _ = policy(obs, mask)
    probs = dist.probs.detach()
    assert probs[0, 2].item() < 1e-6
    assert probs[0, 3].item() < 1e-6
    assert probs[1, 1].item() < 1e-6


def test_get_value_consistent_with_forward():
    policy = PRISMActorCritic(obs_dim=16, n_actions=4)
    obs = torch.randn(3, 16)
    _, v1 = policy(obs)
    v2 = policy.get_value(obs)
    assert torch.allclose(v1, v2, atol=1e-6)
