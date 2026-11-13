"""
DKT-based DRL-SRS baseline scheduler.

DRL-SRS (Deep Reinforcement Learning for Spaced Repetition Scheduling)
systems (e.g., Reddy et al. 2021, Zhou et al. 2020) use a recurrent
knowledge-state model as their core student representation.  For the
retrieval-based harness evaluation, the relevant component is the
knowledge state estimator — a DKT (Piech et al. 2015) LSTM network.

Architecture
------------
    Input  : x_t = emb(q_t + N * r_t)                   (hidden_dim,)
    Hidden : (h_t, c_t) = LSTM(x_t, (h_{t-1}, c_{t-1}))
    Output : y_t = σ(Linear(h_t))                        (N,)

    y_t[j] = P(correct for concept j | history up to t)
    → serves as R estimate for any concept given student's current state.

    Training minimises BCE(y_t[q_{t+1}], r_{t+1}). The state after response
    t predicts the next response, matching the predict-before-update harness.

Harness interface
-----------------
    .update(student_id, concept_label, correct, rt_ms, timestamp)
        → one LSTM step; caches (h, c, y) per student (O(1))

    .retrievability(student_id, concept_label, at_time)
        → returns cached y[concept_idx]  (O(1))
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class DKTModel(nn.Module):
    """Single-layer LSTM knowledge tracer."""

    def __init__(self, n_concepts: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.n_concepts = n_concepts
        self.emb  = nn.Embedding(2 * n_concepts, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out  = nn.Linear(hidden_dim, n_concepts)

    def forward(
        self,
        q: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Full-sequence forward.

        q : (batch, seq_len) long — concept indices
        r : (batch, seq_len) long — correctness 0/1

        Returns
        -------
        y : (batch, seq_len, n_concepts) float — P(correct) per concept per step
        """
        x   = self.emb(q + self.n_concepts * r)   # (B, T, hidden)
        h,_ = self.lstm(x)                          # (B, T, hidden)
        y   = torch.sigmoid(self.out(self.drop(h))) # (B, T, N)
        return y


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _build_sequences(
    df,
    label_to_idx: dict[str, int],
    max_seq_len: int = 200,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    df = df.sort_values(["student_id", "timestamp"])
    seqs = []
    for _, grp in df.groupby("student_id", sort=False):
        grp = grp.sort_values("timestamp")
        q = [label_to_idx.get(lbl, 0) for lbl in grp["concept_label"]]
        r = grp["correct"].astype(int).tolist()
        q = q[-max_seq_len:]
        r = r[-max_seq_len:]
        if len(q) < 2:
            continue
        seqs.append((
            torch.tensor(q, dtype=torch.long),
            torch.tensor(r, dtype=torch.long),
        ))
    return seqs


def _next_response_batch(batch, device):
    """Align observed histories with next responses; zero is a valid concept."""
    q = pad_sequence([s[0][:-1] for s in batch], batch_first=True).to(device)
    r = pad_sequence([s[1][:-1] for s in batch], batch_first=True).to(device)
    next_q = pad_sequence([s[0][1:] for s in batch], batch_first=True).to(device)
    next_r = pad_sequence([s[1][1:] for s in batch], batch_first=True).to(device)
    lengths = torch.tensor([len(s[0]) - 1 for s in batch], device=device)
    mask = torch.arange(q.shape[1], device=device)[None, :] < lengths[:, None]
    return q, r, next_q, next_r, mask


def train_dkt(
    df,
    label_to_idx: dict[str, int],
    n_concepts:   int   = 101,
    hidden_dim:   int   = 128,
    dropout:      float = 0.2,
    n_epochs:     int   = 20,
    batch_size:   int   = 64,
    lr:           float = 1e-3,
    device:       Optional[torch.device] = None,
) -> DKTModel:
    """Train a DKT model and return it in eval mode."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info("Training DKT/DRL-SRS on %s (%d students) …", device, df["student_id"].nunique())

    model = DKTModel(n_concepts, hidden_dim, dropout).to(device)
    seqs  = _build_sequences(df, label_to_idx)
    if not seqs:
        raise ValueError("DKT training requires a learner with at least two interactions")
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit  = nn.BCELoss()

    for epoch in range(1, n_epochs + 1):
        model.train()
        idx     = torch.randperm(len(seqs)).tolist()
        ep_loss = 0.0
        n_steps = 0

        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start : start + batch_size]
            q_pad, r_pad, next_q, next_r, mask = _next_response_batch(
                [seqs[i] for i in batch_idx], device
            )
            y = model(q_pad, r_pad)
            y_q = y.gather(-1, next_q.unsqueeze(-1)).squeeze(-1)
            loss = crit(y_q[mask], next_r[mask].float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            n_steps += 1

        if epoch % 5 == 0 or epoch == 1:
            logger.info("  DKT epoch %2d/%d  loss=%.4f", epoch, n_epochs, ep_loss / n_steps)

    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Harness wrapper
# ─────────────────────────────────────────────────────────────────────────────

_LSTMState = tuple[torch.Tensor, torch.Tensor]


class DKTScheduler:
    """Wraps a trained DKT model for use with the EvaluationHarness.

    State per student: (h, c, y) — one LSTM state and one prediction vector.
    All updates and lookups are O(1) per call.
    """

    def __init__(
        self,
        model:        DKTModel,
        label_to_idx: dict[str, int],
        device:       Optional[torch.device] = None,
    ) -> None:
        self.device       = device or torch.device("cpu")
        self.model        = model.eval().to(self.device)
        self.label_to_idx = label_to_idx
        self.n_concepts   = model.n_concepts
        # {student_id: (h, c, y)}  — y is (1, n_concepts) current predictions
        self._states: dict[int, tuple] = {}

    def _get_state(self, student_id: int):
        if student_id not in self._states:
            h = torch.zeros(1, 1, self.model.lstm.hidden_size, device=self.device)
            c = torch.zeros(1, 1, self.model.lstm.hidden_size, device=self.device)
            # Initial uniform prediction (no history)
            y = torch.full((1, self.n_concepts), 0.5, device=self.device)
            self._states[student_id] = (h, c, y)
        return self._states[student_id]

    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp,
    ) -> None:
        q_idx = self.label_to_idx.get(concept_label, 0)
        x_idx = q_idx + self.n_concepts * int(correct)
        h, c, _ = self._get_state(student_id)
        with torch.no_grad():
            x   = self.model.emb(torch.tensor([[x_idx]], device=self.device))  # (1, 1, hidden)
            h_n, (h_new, c_new) = self.model.lstm(x, (h, c))
            y_n = torch.sigmoid(self.model.out(self.model.drop(h_n.squeeze(1))))  # (1, N)
        self._states[student_id] = (h_new, c_new, y_n)

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time,
    ) -> float:
        q_idx   = self.label_to_idx.get(concept_label, 0)
        _, _, y = self._get_state(student_id)
        return float(y[0, q_idx].clamp(0.0, 1.0))
