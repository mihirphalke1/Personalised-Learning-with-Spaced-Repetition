#!/usr/bin/env python
"""
Train the GAT encoder on the concept graph and save a checkpoint.

Usage (from backend/ with venv active):
    python scripts/train_gat_encoder.py

Optional flags:
    --epochs N          training epochs (default 300)
    --embed-dim D       embedding dimension (default 64)
    --hidden-channels H per-head hidden size in layer 1 (default 32)
    --heads K           number of attention heads in layer 1 (default 4)
    --dropout P         dropout rate (default 0.15)
    --lr LR             learning rate (default 1e-3)
    --patience N        early-stopping patience (default 40)
    --no-acc-loss       disable accuracy supervision loss
    --checkpoint PATH   output path (default results/gat_encoder.pt)
    --verify            run verification suite after training and exit
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.graph.gat_encoder import GATEncoder, GATEncoderTrainer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train GAT encoder")
    p.add_argument("--epochs",           type=int,   default=300)
    p.add_argument("--embed-dim",        type=int,   default=64)
    p.add_argument("--hidden-channels",  type=int,   default=32)
    p.add_argument("--heads",            type=int,   default=4)
    p.add_argument("--dropout",          type=float, default=0.15)
    p.add_argument("--lr",               type=float, default=1e-3)
    p.add_argument("--patience",         type=int,   default=40)
    p.add_argument("--no-acc-loss",      action="store_true")
    p.add_argument("--checkpoint",       type=Path,
                   default=_BACKEND / "results" / "gat_encoder.pt")
    p.add_argument("--verify",           action="store_true",
                   help="Load existing checkpoint and run verification only")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    return float((a * b).sum())


def verify(checkpoint_path: Path) -> None:
    """Print a structured verification report for the saved embeddings."""
    enc, meta = GATEncoder.load(checkpoint_path)
    Z          = meta["embeddings"]        # (N, D)
    labels     = meta["node_labels"]
    label_idx  = {l: i for i, l in enumerate(labels)}
    n_epochs   = meta["epoch"]
    final_loss = meta["train_loss"][-1] if meta["train_loss"] else float("nan")

    print(f"\n{'═'*60}")
    print("  GAT Encoder Verification")
    print(f"{'═'*60}")
    print(f"  Checkpoint  : {checkpoint_path}")
    print(f"  Epochs run  : {n_epochs}")
    print(f"  Final loss  : {final_loss:.5f}")
    print(f"  Embed shape : {tuple(Z.shape)}")
    print(f"  Embed range : [{Z.min():.3f}, {Z.max():.3f}]")
    print(f"  Embed mean  : {Z.mean():.4f}  std: {Z.std():.4f}")

    # ── Cosine similarity: prerequisite pairs vs random pairs ────────────────
    graph_path = _BACKEND / "data" / "processed" / "concept_graph.pkl"
    graph      = pickle.load(open(graph_path, "rb"))
    edges      = list(graph.graph.edges())

    edge_sims  = []
    for u, v in edges:
        if u in label_idx and v in label_idx:
            sim = _cosine_sim(Z[label_idx[u]], Z[label_idx[v]])
            edge_sims.append(sim)

    # Sample same number of random non-edge pairs
    rng        = np.random.default_rng(0)
    edge_set   = set((u, v) for u, v in edges)
    rand_sims  = []
    n_nodes    = len(labels)
    attempts   = 0
    while len(rand_sims) < len(edge_sims) and attempts < 10_000:
        i = rng.integers(n_nodes)
        j = rng.integers(n_nodes)
        lbl_i, lbl_j = labels[i], labels[j]
        if i != j and (lbl_i, lbl_j) not in edge_set and (lbl_j, lbl_i) not in edge_set:
            rand_sims.append(_cosine_sim(Z[i], Z[j]))
        attempts += 1

    print(f"\n  Cosine similarity (prerequisite edges vs random pairs):")
    print(f"  {'':4s}  Edge pairs  : mean={np.mean(edge_sims):.4f}  "
          f"std={np.std(edge_sims):.4f}  n={len(edge_sims)}")
    print(f"  {'':4s}  Random pairs: mean={np.mean(rand_sims):.4f}  "
          f"std={np.std(rand_sims):.4f}  n={len(rand_sims)}")

    delta = np.mean(edge_sims) - np.mean(rand_sims)
    status = "✓ PASS" if delta > 0 else "✗ FAIL"
    print(f"  {'':4s}  Δ (edge − random) = {delta:+.4f}  → {status}")

    # ── Top-5 nearest neighbours for three example concepts ──────────────────
    Z_norm  = F.normalize(Z.float(), dim=-1)
    sim_mat = (Z_norm @ Z_norm.T).numpy()

    examples = [
        "Addition Whole Numbers",
        "Equation Solving Two or Fewer Steps",
        "Circle Graph",
    ]
    print(f"\n  Top-5 nearest neighbours (by cosine similarity):")
    for lbl in examples:
        if lbl not in label_idx:
            continue
        idx  = label_idx[lbl]
        row  = sim_mat[idx].copy()
        row[idx] = -1.0   # exclude self
        top5 = np.argsort(row)[-5:][::-1]
        print(f"\n  {lbl!r}")
        for rank, j in enumerate(top5, 1):
            print(f"    {rank}. {labels[j]:<50s}  sim={row[j]:.4f}")

    print(f"\n{'═'*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger()

    if args.verify:
        verify(args.checkpoint)
        return

    # ── Load concept graph ───────────────────────────────────────────────────
    graph_path = _BACKEND / "data" / "processed" / "concept_graph.pkl"
    log.info("Loading concept graph from %s", graph_path)
    graph    = pickle.load(open(graph_path, "rb"))
    pyg_data = graph.to_pyg()
    log.info("Graph: %d nodes, %d edges", pyg_data.x.shape[0], pyg_data.edge_index.shape[1])

    # ── Per-concept accuracy from interactions ───────────────────────────────
    concept_accuracy: dict[str, float] | None = None
    if not args.no_acc_loss:
        interactions_path = _BACKEND / "data" / "processed" / "assistments_interactions.csv"
        log.info("Computing per-concept accuracy from %s", interactions_path)
        df      = pd.read_csv(interactions_path)
        acc_ser = df.groupby("concept_label")["correct"].mean()
        concept_accuracy = acc_ser.to_dict()
        log.info("Per-concept accuracy computed for %d concepts", len(concept_accuracy))

    # ── Build encoder + trainer ──────────────────────────────────────────────
    encoder = GATEncoder(
        in_channels     = pyg_data.x.shape[1],
        hidden_channels = args.hidden_channels,
        embed_dim       = args.embed_dim,
        heads           = args.heads,
        dropout         = args.dropout,
    )
    n_params = sum(p.numel() for p in encoder.parameters())
    log.info(
        "GATEncoder: %d params  [%d → %d×%d → %d]",
        n_params, pyg_data.x.shape[1],
        args.hidden_channels, args.heads, args.embed_dim,
    )

    trainer = GATEncoderTrainer(
        encoder,
        lr           = args.lr,
        patience     = args.patience,
    )

    # ── Train ────────────────────────────────────────────────────────────────
    log.info("Starting training …")
    trainer.fit(
        pyg_data,
        concept_accuracy = concept_accuracy,
        n_epochs         = args.epochs,
        log_every        = 50,
    )

    # ── Save checkpoint ──────────────────────────────────────────────────────
    trainer.save(args.checkpoint, pyg_data=pyg_data)

    # ── Quick inline verification ────────────────────────────────────────────
    verify(args.checkpoint)


if __name__ == "__main__":
    main()
