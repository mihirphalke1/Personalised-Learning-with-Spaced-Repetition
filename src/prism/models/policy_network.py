"""PPO actor-critic with action masking."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


class PRISMActorCritic(nn.Module):
    """Shared trunk, separate actor and critic heads.

    Orthogonal init with a low gain on the final actor layer keeps the initial
    policy close to uniform and helps PPO optimize stably.
    """

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ELU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

        for module in self.modules():
            if isinstance(module, nn.Linear):
                gain = 0.01 if module.out_features == n_actions else 1.0
                nn.init.orthogonal_(module.weight, gain=gain)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Categorical, torch.Tensor]:
        features = self.trunk(obs)
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=logits)
        return dist, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.trunk(obs)).squeeze(-1)
