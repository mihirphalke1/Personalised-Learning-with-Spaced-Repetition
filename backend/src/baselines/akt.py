"""
AKT (Attentive Knowledge Tracing, Ghosh et al. 2020) baseline.

Wraps the pykt-toolkit AKT model with a harness-compatible scheduler.  AKT uses
monotonic (distance-aware) self-attention and is one of the strongest KT
predictors; like the other deep models it schedules only via the argmin-R proxy.

We instantiate AKT with n_pid=0 (concept-level, no problem-difficulty Rasch
term), matching the concept-label granularity of the rest of the pipeline.

pykt AKT semantics (verified from source)
-----------------------------------------
    preds, reg_loss = model(q_data, target)
    The knowledge retriever's final block uses mask=0 ("dont peek current
    response"), so preds[i] predicts the response to q_data[i] using the current
    question plus interactions 0..i-1 only.  target[i] is therefore never leaked
    into preds[i]; loss = BCE(preds, target) over valid positions (no shift).

Incremental inference (recompute)
---------------------------------
To score a query concept `cnew` given a history of L interactions, append it with
a dummy response and read preds[-1] (the dummy is masked out of its own
prediction):
    q_data = hist_c + [cnew]        (len L+1)
    target = hist_r + [0]           (len L+1)  ← dummy, not used for position L
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from pykt.models.akt import AKT

logger = logging.getLogger(__name__)

MAX_SEQ = 200   # history cap for speed (AKT uses no fixed positional embedding)


def _build_sequences(df, label_to_idx: dict[str, int], max_seq_len: int = MAX_SEQ):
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
        seqs.append((torch.tensor(q, dtype=torch.long),
                     torch.tensor(r, dtype=torch.long)))
    return seqs


def train_akt(
    df,
    label_to_idx: dict[str, int],
    n_concepts:   int   = 101,
    d_model:      int   = 64,
    n_blocks:     int   = 2,
    num_heads:    int   = 8,
    dropout:      float = 0.2,
    n_epochs:     int   = 20,
    batch_size:   int   = 64,
    lr:           float = 1e-3,
    device:       Optional[torch.device] = None,
) -> AKT:
    """Train a pykt AKT model (n_pid=0) with BCE on the response task."""
    device = device or torch.device("cpu")
    logger.info("Training AKT on %s (%d students) …", device, df["student_id"].nunique())

    model = AKT(n_question=n_concepts, n_pid=0, d_model=d_model, n_blocks=n_blocks,
                dropout=dropout, num_attn_heads=num_heads, kq_same=1,
                emb_type="qid").to(device)
    seqs = _build_sequences(df, label_to_idx)
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.BCELoss()

    for epoch in range(1, n_epochs + 1):
        model.train()
        idx = torch.randperm(len(seqs)).tolist()
        ep_loss, n_steps = 0.0, 0
        for start in range(0, len(idx), batch_size):
            batch = [seqs[i] for i in idx[start:start + batch_size]]
            q   = pad_sequence([b[0] for b in batch], batch_first=True, padding_value=0).to(device)
            tgt = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=0).to(device)
            lens = torch.tensor([len(b[0]) for b in batch], device=device)
            mask = torch.arange(q.shape[1], device=device).unsqueeze(0) < lens.unsqueeze(1)

            preds, reg_loss = model(q, tgt)            # (B, T), scalar
            loss = crit(preds[mask].clamp(1e-6, 1 - 1e-6), tgt[mask].float()) + reg_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); n_steps += 1
        if epoch % 5 == 0 or epoch == 1:
            logger.info("  AKT epoch %2d/%d  loss=%.4f", epoch, n_epochs, ep_loss / n_steps)

    model.eval()
    return model


class AKTScheduler:
    """Harness-compatible wrapper around a trained pykt AKT."""

    def __init__(
        self,
        model:        AKT,
        label_to_idx: dict[str, int],
        device:       Optional[torch.device] = None,
    ) -> None:
        self.device       = device or torch.device("cpu")
        self.model        = model.eval().to(self.device)
        self.label_to_idx = label_to_idx
        self._hist: dict[int, list[tuple[int, int]]] = {}

    def update(self, student_id: int, concept_label: str, correct: int,
               rt_ms: float, timestamp) -> None:
        q_idx = self.label_to_idx.get(concept_label, 0)
        self._hist.setdefault(student_id, []).append((q_idx, int(correct)))

    def retrievability(self, student_id: int, concept_label: str, at_time) -> float:
        cnew = self.label_to_idx.get(concept_label, 0)
        hist = self._hist.get(student_id, [])[-MAX_SEQ:]
        q_list = [h[0] for h in hist] + [cnew]
        t_list = [h[1] for h in hist] + [0]              # dummy response for query
        q = torch.tensor([q_list], dtype=torch.long, device=self.device)
        t = torch.tensor([t_list], dtype=torch.long, device=self.device)
        with torch.no_grad():
            preds, _ = self.model(q, t)                  # (1, L+1)
        return float(preds[0, -1].clamp(0.0, 1.0))
