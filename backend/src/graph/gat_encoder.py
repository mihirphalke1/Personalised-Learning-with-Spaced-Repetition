"""
Graph Attention Network (GAT) encoder for the SRS concept graph.

Produces a dense embedding for each of the 101 concept nodes that captures
both the node's own features (freq_norm, avg_accuracy, rt_norm) and the
features of its neighbours, weighted by learned attention coefficients.

Architecture
------------
    Layer 1: GATConv(3 → 32, heads=4, concat=True)  →  (N, 128)
    ELU + dropout
    Layer 2: GATConv(128 → embed_dim, heads=1, concat=False)  →  (N, embed_dim)

Default embed_dim = 64.

The encoder is trained with three joint losses on the concept graph:

  1. Node reconstruction  (MSE):  decode embedding back to input features.
  2. Link prediction      (BCE):  positive edges from the graph + negative sampling.
  3. Accuracy regression  (MSE):  predict per-concept mean accuracy from
                                   the interaction data (uses real student outcomes).

Loss weights: α=1.0 (reconstruction) + β=1.0 (link pred) + γ=2.0 (accuracy).

MPS acceleration is used automatically when available; falls back to CPU.

Checkpoint format  (saved with torch.save):
    {
      "model_state":  state_dict,
      "hyperparams":  { in_channels, hidden_channels, embed_dim, heads, dropout },
      "embeddings":   (N, embed_dim) float tensor — pre-computed for convenience,
      "node_labels":  list[str] — row order matching embeddings,
      "train_loss":   list[float] — loss per epoch,
      "epoch":        int,
    }

Public API
----------
    encoder = GATEncoder(in_channels=3, embed_dim=64)
    z       = encoder(x, edge_index)           # (N, 64)

    trainer = GATEncoderTrainer(encoder)
    trainer.fit(pyg_data, concept_accuracy, n_epochs=300)
    trainer.save(path)

    encoder, meta = GATEncoder.load(path)
    z = meta["embeddings"]                     # ready-to-use, no forward pass needed
"""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv
from torch_geometric.utils import add_self_loops, negative_sampling, to_undirected

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Device selection
# ─────────────────────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class GATEncoder(nn.Module):
    """Two-layer GAT encoder for small concept graphs (~100 nodes).

    Parameters
    ----------
    in_channels     : number of input node features (3 for the concept graph)
    hidden_channels : per-head size in layer 1
    embed_dim       : final embedding dimension (output per node)
    heads           : number of attention heads in layer 1
    dropout         : dropout rate applied between layers and inside attention
    """

    def __init__(
        self,
        in_channels:     int   = 3,
        hidden_channels: int   = 32,
        embed_dim:       int   = 64,
        heads:           int   = 4,
        dropout:         float = 0.15,
    ) -> None:
        super().__init__()
        self.in_channels     = in_channels
        self.hidden_channels = hidden_channels
        self.embed_dim       = embed_dim
        self.heads           = heads
        self.dropout         = dropout

        # Layer 1: concat mode → output dim = hidden_channels * heads
        self.conv1 = GATConv(
            in_channels, hidden_channels,
            heads=heads, concat=True,
            dropout=dropout, add_self_loops=True,
        )
        mid_dim = hidden_channels * heads   # 128 with defaults

        # Layer 2: single head, average mode → output dim = embed_dim
        self.conv2 = GATConv(
            mid_dim, embed_dim,
            heads=1, concat=False,
            dropout=dropout, add_self_loops=True,
        )

        # Layer norm keeps embeddings well-conditioned on small graphs
        self.norm1 = nn.LayerNorm(mid_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Return (N, embed_dim) node embeddings.

        Parameters
        ----------
        x          : (N, in_channels) node feature matrix
        edge_index : (2, E) COO edge index
        """
        x = self.conv1(x, edge_index)
        x = self.norm1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = self.norm2(x)
        return x

    @property
    def hyperparams(self) -> dict:
        return {
            "in_channels":     self.in_channels,
            "hidden_channels": self.hidden_channels,
            "embed_dim":       self.embed_dim,
            "heads":           self.heads,
            "dropout":         self.dropout,
        }

    @classmethod
    def load(cls, path: str | Path) -> tuple["GATEncoder", dict]:
        """Load from a checkpoint produced by GATEncoderTrainer.save().

        Returns
        -------
        (encoder, metadata_dict)
            encoder   — GATEncoder with loaded weights, in eval mode
            metadata  — full checkpoint dict including 'embeddings' and 'node_labels'
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        enc  = cls(**ckpt["hyperparams"])
        enc.load_state_dict(ckpt["model_state"])
        enc.eval()
        return enc, ckpt


# ─────────────────────────────────────────────────────────────────────────────
# Decoder helpers (used only during training)
# ─────────────────────────────────────────────────────────────────────────────

class _NodeDecoder(nn.Module):
    """Linear decoder: embedding → reconstructed input features."""
    def __init__(self, embed_dim: int, out_channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(embed_dim, out_channels)

    def forward(self, z: Tensor) -> Tensor:
        return self.fc(z)


def _link_pred_loss(
    z:          Tensor,
    pos_edges:  Tensor,
    num_nodes:  int,
    neg_ratio:  int = 2,
) -> Tensor:
    """Binary cross-entropy link prediction loss with negative sampling."""
    # Positive pairs
    src_p  = pos_edges[0]
    dst_p  = pos_edges[1]
    pos_score = (z[src_p] * z[dst_p]).sum(dim=-1)

    # Negative samples (same edge count × neg_ratio)
    neg_edges = negative_sampling(
        pos_edges, num_nodes=num_nodes,
        num_neg_samples=pos_edges.shape[1] * neg_ratio,
        method="dense",
    )
    src_n  = neg_edges[0]
    dst_n  = neg_edges[1]
    neg_score = (z[src_n] * z[dst_n]).sum(dim=-1)

    scores = torch.cat([pos_score, neg_score])
    labels = torch.cat([
        torch.ones_like(pos_score),
        torch.zeros_like(neg_score),
    ])
    return F.binary_cross_entropy_with_logits(scores, labels)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class GATEncoderTrainer:
    """Trains a GATEncoder with reconstruction + link-pred + accuracy losses.

    Parameters
    ----------
    encoder       : GATEncoder instance to train (mutated in place)
    lr            : Adam learning rate
    weight_decay  : L2 regularisation
    alpha         : weight for node reconstruction loss
    beta          : weight for link prediction loss
    gamma         : weight for accuracy regression loss (requires concept_accuracy)
    patience      : early-stopping patience (epochs without improvement)
    device        : torch device; defaults to MPS if available else CPU
    """

    def __init__(
        self,
        encoder:      GATEncoder,
        lr:           float = 1e-3,
        weight_decay: float = 1e-4,
        alpha:        float = 1.0,
        beta:         float = 1.0,
        gamma:        float = 2.0,
        patience:     int   = 40,
        device:       Optional[torch.device] = None,
    ) -> None:
        self.encoder      = encoder
        self.lr           = lr
        self.weight_decay = weight_decay
        self.alpha        = alpha
        self.beta         = beta
        self.gamma        = gamma
        self.patience     = patience
        self.device       = device or _get_device()
        self.train_losses: list[float] = []

    # ── Public interface ─────────────────────────────────────────────────────

    def fit(
        self,
        pyg_data,
        concept_accuracy: Optional[dict[str, float]] = None,
        n_epochs: int = 300,
        log_every: int = 50,
        seed: int = 42,
    ) -> "GATEncoderTrainer":
        """Train the encoder.

        Parameters
        ----------
        pyg_data : torch_geometric.data.Data
            Output of ConceptGraph.to_pyg(). Must have .x, .edge_index, .node_labels.
        concept_accuracy : dict[str, float], optional
            {concept_label: mean_accuracy} computed from interaction data.
            When provided, an accuracy-regression loss is added.
        n_epochs : int
        log_every : int
        seed : int

        Returns
        -------
        self (for chaining)
        """
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        dev = self.device
        logger.info("Training GATEncoder on device=%s for %d epochs", dev, n_epochs)

        # ── Move data to device ───────────────────────────────────────────────
        x          = pyg_data.x.to(dev)
        edge_index = pyg_data.edge_index.to(dev)

        # For link prediction use undirected edges (structure is symmetric for
        # learning representations even though the DAG is directed)
        edge_index_undir = to_undirected(edge_index, num_nodes=x.shape[0])
        n_nodes          = x.shape[0]

        # Accuracy supervision vector aligned to node order
        acc_target: Optional[Tensor] = None
        if concept_accuracy is not None and len(concept_accuracy) > 0:
            labels    = pyg_data.node_labels
            acc_vec   = [concept_accuracy.get(lbl, 0.65) for lbl in labels]
            acc_target = torch.tensor(acc_vec, dtype=torch.float32, device=dev)

        # ── Sub-modules ───────────────────────────────────────────────────────
        enc     = self.encoder.to(dev)
        decoder = _NodeDecoder(enc.embed_dim, x.shape[1]).to(dev)

        # Accuracy predictor: small MLP to avoid overfitting (101 points)
        acc_head = nn.Sequential(
            nn.Linear(enc.embed_dim, 32),
            nn.ELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        ).to(dev) if acc_target is not None else None

        params = list(enc.parameters()) + list(decoder.parameters())
        if acc_head is not None:
            params += list(acc_head.parameters())
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

        # ── Training loop ─────────────────────────────────────────────────────
        best_loss  = float("inf")
        best_state = {k: v.clone() for k, v in enc.state_dict().items()}
        no_improve = 0

        enc.train()
        decoder.train()
        if acc_head is not None:
            acc_head.train()

        for epoch in range(1, n_epochs + 1):
            opt.zero_grad()

            z     = enc(x, edge_index)
            x_hat = decoder(z)

            loss_recon = F.mse_loss(x_hat, x)
            loss_link  = _link_pred_loss(z, edge_index_undir, n_nodes, neg_ratio=2)
            loss       = self.alpha * loss_recon + self.beta * loss_link

            if acc_head is not None and acc_target is not None:
                acc_pred   = acc_head(z).squeeze(-1)
                loss_acc   = F.mse_loss(acc_pred, acc_target)
                loss       = loss + self.gamma * loss_acc

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()

            loss_val = loss.item()
            self.train_losses.append(loss_val)

            if epoch % log_every == 0:
                logger.info("  epoch %4d / %d   loss = %.5f", epoch, n_epochs, loss_val)

            # Early stopping
            if loss_val < best_loss - 1e-6:
                best_loss  = loss_val
                best_state = {k: v.clone().cpu() for k, v in enc.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logger.info("  Early stop at epoch %d (best loss %.5f)", epoch, best_loss)
                    break

        # Restore best weights
        enc.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        self._best_loss  = best_loss
        self._acc_head   = acc_head
        logger.info("Training done. Best loss = %.5f", best_loss)
        return self

    def encode(self, pyg_data) -> Tensor:
        """Return (N, embed_dim) embeddings using the trained encoder (CPU tensor)."""
        dev = self.device
        self.encoder.eval()
        with torch.no_grad():
            z = self.encoder(pyg_data.x.to(dev), pyg_data.edge_index.to(dev))
        return z.cpu()

    def save(self, path: str | Path, pyg_data=None) -> None:
        """Save checkpoint.  Includes pre-computed embeddings if pyg_data is given."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        embeddings = self.encode(pyg_data).numpy() if pyg_data is not None else None
        node_labels = list(pyg_data.node_labels) if pyg_data is not None else None

        ckpt = {
            "model_state":  {k: v.cpu() for k, v in self.encoder.state_dict().items()},
            "hyperparams":  self.encoder.hyperparams,
            "embeddings":   torch.tensor(embeddings) if embeddings is not None else None,
            "node_labels":  node_labels,
            "train_loss":   self.train_losses,
            "epoch":        len(self.train_losses),
        }
        torch.save(ckpt, path)
        logger.info("Checkpoint saved to %s", path)
