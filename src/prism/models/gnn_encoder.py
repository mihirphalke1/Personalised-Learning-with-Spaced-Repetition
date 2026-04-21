"""
2-layer Graph Attention Network encoder.

Input:  ``[N, 7]`` node features = 3 static (difficulty, initial_stability_norm,
        degree_norm) concatenated with 4 dynamic memory features from
        :class:`prism.memory.LearnerMemoryProfile`.
Output: ``[N, 64]`` concept embeddings to be consumed by the policy network
        (and exposed for interpretability).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from prism.memory.decay import LearnerMemoryProfile


class KnowledgeGraphEncoder(nn.Module):
    IN_CHANNELS = 7
    HIDDEN = 32
    HEADS = 4
    OUT_CHANNELS = 64

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = float(dropout)

        self.conv1 = GATConv(
            in_channels=self.IN_CHANNELS,
            out_channels=self.HIDDEN,
            heads=self.HEADS,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.conv2 = GATConv(
            in_channels=self.HIDDEN * self.HEADS,
            out_channels=self.OUT_CHANNELS,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm1 = nn.LayerNorm(self.HIDDEN * self.HEADS)
        self.norm2 = nn.LayerNorm(self.OUT_CHANNELS)
        self._last_attention: Optional[tuple] = None

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor:
        if return_attention:
            h, attn = self.conv1(x, edge_index, return_attention_weights=True)
            self._last_attention = attn
        else:
            h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        return h

    @torch.no_grad()
    def get_attention_weights(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple:
        self.eval()
        _, attn = self.conv1(x, edge_index, return_attention_weights=True)
        return attn

    @torch.no_grad()
    def encode_learner_state(
        self,
        static_x: torch.Tensor,
        edge_index: torch.Tensor,
        memory_profile: LearnerMemoryProfile,
        concept_ids: List[int],
        current_time: float,
    ) -> torch.Tensor:
        self.eval()
        dyn_x = build_dynamic_node_features(static_x, memory_profile, concept_ids, current_time)
        return self.forward(dyn_x, edge_index)


def build_dynamic_node_features(
    static_features: torch.Tensor,
    memory_profile: LearnerMemoryProfile,
    concept_ids: List[int],
    current_time: float,
) -> torch.Tensor:
    """Concatenate static graph features with dynamic memory features.

    Returns a ``[N, 7]`` tensor in the order expected by
    :class:`KnowledgeGraphEncoder`.
    """
    mem = memory_profile.get_memory_vector(concept_ids, current_time)
    mem_t = torch.as_tensor(mem, dtype=torch.float)

    n = len(concept_ids)
    if static_features.shape[0] != n:
        padded = torch.zeros(n, static_features.shape[1], dtype=static_features.dtype)
        k = min(n, static_features.shape[0])
        padded[:k] = static_features[:k]
        static_features = padded

    return torch.cat([static_features.to(torch.float), mem_t], dim=1)


def load_gnn_encoder(checkpoint_path: Optional[str | Path] = None) -> KnowledgeGraphEncoder:
    model = KnowledgeGraphEncoder()
    if checkpoint_path is not None:
        state = torch.load(Path(checkpoint_path), map_location="cpu")
        model.load_state_dict(state)
    return model
