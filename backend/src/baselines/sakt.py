"""
SAKT (Self-Attentive Knowledge Tracing, Pandey & Karypis 2019) baseline.

Wraps the pykt-toolkit SAKT model with a harness-compatible scheduler, matching
the DKT / DKVMN baseline pattern.  SAKT is a strong recall *predictor* (attention
over the interaction history) but, like the other deep KT models, is used for
scheduling only through the argmin-R proxy — it has no native review policy.

pykt SAKT semantics (verified from source)
------------------------------------------
    p = model(q, r, qry)
        q, r : interaction history (concept idx, response) — length L
        qry  : query concepts                              — length L
    Blocks apply a causal (upper-triangular) mask, so position i predicts
    qry[i] attending to interactions 0..i inclusive.  Training therefore uses
    q=c[:-1], r=resp[:-1], qry=c[1:], target=resp[1:] (no answer leak).

Incremental inference (recompute)
---------------------------------
To score an arbitrary query concept `cnew` given a student's history of L
interactions, we place `cnew` at the final query position and read p[-1]:
    q   = hist_c                 (len L)
    r   = hist_r                 (len L)
    qry = hist_c[1:] + [cnew]    (len L; only the last position is read)
Position L-1 then predicts `cnew` attending to all L past interactions.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from pykt.models.sakt import SAKT

logger = logging.getLogger(__name__)

SEQ_LEN = 200   # fixed positional-embedding length; histories are capped to this


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _build_sequences(df, label_to_idx: dict[str, int], max_seq_len: int = SEQ_LEN):
    df = df.sort_values(["student_id", "timestamp"])
    seqs = []
    for _, grp in df.groupby("student_id", sort=False):
        grp = grp.sort_values("timestamp")
        q = [label_to_idx.get(lbl, 0) for lbl in grp["concept_label"]]
        r = grp["correct"].astype(int).tolist()
        q = q[-(max_seq_len + 1):]
        r = r[-(max_seq_len + 1):]
        if len(q) < 2:
            continue
        seqs.append((torch.tensor(q, dtype=torch.long),
                     torch.tensor(r, dtype=torch.long)))
    return seqs


def train_sakt(
    df,
    label_to_idx: dict[str, int],
    n_concepts:   int   = 101,
    emb_size:     int   = 64,
    num_heads:    int   = 8,
    dropout:      float = 0.2,
    n_epochs:     int   = 20,
    batch_size:   int   = 64,
    lr:           float = 1e-3,
    device:       Optional[torch.device] = None,
) -> SAKT:
    """Train a pykt SAKT model (BCE on the shifted next-response task)."""
    device = device or torch.device("cpu")
    logger.info("Training SAKT on %s (%d students) …", device, df["student_id"].nunique())

    model = SAKT(num_c=n_concepts, seq_len=SEQ_LEN, emb_size=emb_size,
                 num_attn_heads=num_heads, dropout=dropout, emb_type="qid").to(device)
    seqs = _build_sequences(df, label_to_idx)
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.BCELoss()

    for epoch in range(1, n_epochs + 1):
        model.train()
        idx = torch.randperm(len(seqs)).tolist()
        ep_loss, n_steps = 0.0, 0
        for start in range(0, len(idx), batch_size):
            batch = [seqs[i] for i in idx[start:start + batch_size]]
            # q=c[:-1], r=resp[:-1], qry=c[1:], target=resp[1:]
            q   = pad_sequence([b[0][:-1] for b in batch], batch_first=True, padding_value=0).to(device)
            r   = pad_sequence([b[1][:-1] for b in batch], batch_first=True, padding_value=0).to(device)
            qry = pad_sequence([b[0][1:]  for b in batch], batch_first=True, padding_value=0).to(device)
            tgt = pad_sequence([b[1][1:]  for b in batch], batch_first=True, padding_value=0).to(device)
            lens = torch.tensor([len(b[0]) - 1 for b in batch], device=device)
            mask = torch.arange(q.shape[1], device=device).unsqueeze(0) < lens.unsqueeze(1)

            p = model(q, r, qry)                       # (B, T)
            loss = crit(p[mask].clamp(1e-6, 1 - 1e-6), tgt[mask].float())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); n_steps += 1
        if epoch % 5 == 0 or epoch == 1:
            logger.info("  SAKT epoch %2d/%d  loss=%.4f", epoch, n_epochs, ep_loss / n_steps)

    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Harness wrapper
# ─────────────────────────────────────────────────────────────────────────────

class SAKTScheduler:
    """Harness-compatible wrapper around a trained pykt SAKT.

    Per-student state is the (concept, response) history; retrievability
    recomputes an attention pass over that history (bounded by SEQ_LEN).
    """

    def __init__(
        self,
        model:        SAKT,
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
        hist = self._hist.get(student_id, [])
        if not hist:
            return 0.5
        hist = hist[-SEQ_LEN:]
        q = torch.tensor([[h[0] for h in hist]], dtype=torch.long, device=self.device)
        r = torch.tensor([[h[1] for h in hist]], dtype=torch.long, device=self.device)
        qry_list = [h[0] for h in hist[1:]] + [cnew]        # last position = query
        qry = torch.tensor([qry_list], dtype=torch.long, device=self.device)
        with torch.no_grad():
            p = self.model(q, r, qry)                        # (1, L)
        return float(p[0, -1].clamp(0.0, 1.0))
