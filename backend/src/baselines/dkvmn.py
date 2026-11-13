"""
DKVMN (Dynamic Key-Value Memory Network) baseline scheduler.

Uses the pykt-toolkit's DKVMN implementation (Zhang et al., 2017).
The model maintains a per-student value memory M^v that is updated with
each interaction and read to predict P(correct) for any concept.

Architecture
------------
    Key memory   M^k : (size_m, dim_s)  — static, learned
    Value memory M^v : (size_m, dim_s)  — dynamic, one copy per student

    For a query concept q at the current student state:
        k  = k_emb(q)                          (dim_s,)
        w  = softmax(M^k @ k)                  (size_m,) attention
        r  = Σ w_i * M^v_i                     (dim_s,)  read
        f  = tanh(W_f @ [r; k] + b_f)         (dim_s,)
        p  = σ(W_p @ f + b_p)                  scalar   P(correct)

    After observing answer a:
        v = v_emb(q + num_c * a)
        e = σ(W_e @ v + b_e)                   erase vector
        a = tanh(W_a @ v + b_a)                add vector
        M^v ← M^v ⊙ (1 − w ⊗ e) + w ⊗ a

Harness interface
-----------------
    The DKVMN is trained on the training split (BCE, 20 epochs).
    During inference the incremental update/read is O(1) per call —
    only one embedding + matmul step rather than re-running the full
    sequence.

    .update(student_id, concept_label, correct, rt_ms, timestamp)
        → write to student's M^v

    .retrievability(student_id, concept_label, at_time)
        → read P(correct) from student's M^v
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from pykt.models.dkvmn import DKVMN

logger = logging.getLogger(__name__)


def _valid_mask(sequences: list[torch.Tensor], width: int, device: torch.device) -> torch.Tensor:
    """Mask padding by length so concept index zero remains a valid observation."""
    lengths = torch.tensor([len(q) for q in sequences], device=device)
    return torch.arange(width, device=device).unsqueeze(0) < lengths.unsqueeze(1)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _build_sequences(
    df,
    label_to_idx: dict[str, int],
    max_seq_len: int = 200,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Convert interaction DataFrame to per-student (q, r) sequences."""
    import pandas as pd
    df = df.sort_values(["student_id", "timestamp"])
    seqs = []
    for _, grp in df.groupby("student_id", sort=False):
        grp = grp.sort_values("timestamp")
        q = [label_to_idx.get(lbl, 0) for lbl in grp["concept_label"]]
        r = grp["correct"].astype(int).tolist()
        # Truncate from the right (most recent interactions)
        q = q[-max_seq_len:]
        r = r[-max_seq_len:]
        seqs.append((
            torch.tensor(q, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
        ))
    return seqs


def train_dkvmn(
    df,
    label_to_idx: dict[str, int],
    n_concepts:   int   = 101,
    dim_s:        int   = 50,
    size_m:       int   = 20,
    dropout:      float = 0.2,
    n_epochs:     int   = 20,
    batch_size:   int   = 64,
    lr:           float = 1e-3,
    device:       Optional[torch.device] = None,
) -> DKVMN:
    """Train a DKVMN on the interaction DataFrame and return the model."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info("Training DKVMN on %s (%d students) …", device, df["student_id"].nunique())

    model = DKVMN(num_c=n_concepts, dim_s=dim_s, size_m=size_m, dropout=dropout,
                  emb_type="qid").to(device)
    seqs  = _build_sequences(df, label_to_idx)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    crit  = nn.BCELoss()

    for epoch in range(1, n_epochs + 1):
        model.train()
        idx     = torch.randperm(len(seqs)).tolist()
        ep_loss = 0.0
        n_steps = 0

        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start : start + batch_size]
            qs = [seqs[i][0] for i in batch_idx]
            rs = [seqs[i][1] for i in batch_idx]
            q_pad = pad_sequence(qs, batch_first=True, padding_value=0).to(device)
            r_pad = pad_sequence(rs, batch_first=True, padding_value=0).to(device)
            # Concept index zero is valid. Padding is defined by sequence length.
            mask = _valid_mask(qs, q_pad.shape[1], device)

            p = model(q_pad, r_pad.long())          # (batch, seq_len)
            loss = crit(p[mask], r_pad[mask])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            n_steps += 1

        if epoch % 5 == 0 or epoch == 1:
            logger.info("  DKVMN epoch %2d/%d  loss=%.4f", epoch, n_epochs, ep_loss / n_steps)

    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Harness-compatible scheduler wrapper
# ─────────────────────────────────────────────────────────────────────────────

class DKVMNScheduler:
    """Wraps a trained DKVMN for use with the EvaluationHarness.

    Each student gets their own value-memory state.  Reads and writes
    are O(1) incremental operations using the model's layers directly.
    """

    def __init__(
        self,
        model:        DKVMN,
        label_to_idx: dict[str, int],
        device:       Optional[torch.device] = None,
    ) -> None:
        self.device       = device or torch.device("cpu")
        self.model        = model.eval().to(self.device)
        self.label_to_idx = label_to_idx
        # {student_id: M^v tensor (1, size_m, dim_s)}
        self._mv:  dict[int, torch.Tensor] = {}

    def _get_mv(self, student_id: int) -> torch.Tensor:
        if student_id not in self._mv:
            self._mv[student_id] = self.model.Mv0.detach().unsqueeze(0).to(self.device)
        return self._mv[student_id]

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp,
    ) -> None:
        q_idx = self.label_to_idx.get(concept_label, 0)
        mv    = self._get_mv(student_id)
        with torch.no_grad():
            q_t = torch.tensor([[q_idx]], dtype=torch.long, device=self.device)
            r_t = torch.tensor([[int(correct)]], dtype=torch.long, device=self.device)
            x_t = q_t + self.model.num_c * r_t          # (1, 1)
            v_t = self.model.v_emb_layer(x_t).squeeze(1)  # (1, dim_s)
            k_t = self.model.k_emb_layer(q_t).squeeze(1)  # (1, dim_s)
            w_t = torch.softmax(torch.matmul(k_t, self.model.Mk.T), dim=-1)  # (1, N)
            e_t = torch.sigmoid(self.model.e_layer(v_t))   # (1, dim_s)
            a_t = torch.tanh(self.model.a_layer(v_t))      # (1, dim_s)
            mv_new = (
                mv * (1.0 - w_t.unsqueeze(-1) * e_t.unsqueeze(1))
                + w_t.unsqueeze(-1) * a_t.unsqueeze(1)
            )
        self._mv[student_id] = mv_new

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time,
    ) -> float:
        q_idx = self.label_to_idx.get(concept_label, 0)
        mv    = self._get_mv(student_id)
        with torch.no_grad():
            q_t = torch.tensor([[q_idx]], dtype=torch.long, device=self.device)
            k_t = self.model.k_emb_layer(q_t).squeeze(1)    # (1, dim_s)
            w_t = torch.softmax(torch.matmul(k_t, self.model.Mk.T), dim=-1)
            r_t = (w_t.unsqueeze(-1) * mv).sum(dim=1)       # (1, dim_s)
            f_t = torch.tanh(self.model.f_layer(torch.cat([r_t, k_t], dim=-1)))
            p_t = torch.sigmoid(self.model.p_layer(self.model.dropout_layer(f_t)))
        return float(p_t.squeeze().clamp(0.0, 1.0))
