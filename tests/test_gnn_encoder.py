from __future__ import annotations

import pytest
import torch

from prism.memory.decay import LearnerMemoryProfile
from prism.models.gnn_encoder import (
    KnowledgeGraphEncoder,
    build_dynamic_node_features,
)


def test_dynamic_node_features_shape():
    n = 6
    static = torch.rand(n, 3)
    profile = LearnerMemoryProfile({i: 5.0 for i in range(n)}, {i: 0.5 for i in range(n)})
    x = build_dynamic_node_features(static, profile, list(range(n)), current_time=0.5)
    assert x.shape == (n, 7)
    assert torch.isfinite(x).all()


def test_dynamic_node_features_pads_when_static_too_small():
    # Simulates the case where the saved graph has fewer nodes than requested.
    static = torch.rand(4, 3)
    profile = LearnerMemoryProfile({i: 5.0 for i in range(6)}, {i: 0.5 for i in range(6)})
    x = build_dynamic_node_features(static, profile, list(range(6)), current_time=0.0)
    assert x.shape == (6, 7)


def test_gnn_forward_shape():
    n = 8
    static = torch.rand(n, 3)
    profile = LearnerMemoryProfile({i: 5.0 for i in range(n)}, {i: 0.5 for i in range(n)})
    x = build_dynamic_node_features(static, profile, list(range(n)), current_time=0.0)

    # Make a sparse edge set.
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5],
         [1, 2, 3, 4, 5, 6]],
        dtype=torch.long,
    )
    enc = KnowledgeGraphEncoder()
    enc.eval()
    with torch.no_grad():
        out = enc(x, edge_index)
    assert out.shape == (n, KnowledgeGraphEncoder.OUT_CHANNELS)
    assert torch.isfinite(out).all()


def test_gnn_forward_with_empty_edges():
    n = 4
    x = torch.rand(n, 7)
    edge_index = torch.zeros(2, 0, dtype=torch.long)
    enc = KnowledgeGraphEncoder()
    enc.eval()
    with torch.no_grad():
        out = enc(x, edge_index)
    assert out.shape == (n, KnowledgeGraphEncoder.OUT_CHANNELS)
