"""
DKT-Forget (Nagatani et al. 2019) — a *time-aware* deep knowledge tracer.

DKT-Forget augments DKT with forgetting features: for each interaction it embeds
    rgap    — time since this concept was last seen   (log2 minutes, bucketed)
    sgap    — time since the last interaction (any)    (log2 minutes, bucketed)
    pcount  — number of prior attempts of the concept  (log2 count, bucketed)
and integrates them into both the LSTM input and the output layer.  Crucially,
the *output* uses the gap that applies to the predicted item, so unlike plain
DKT / DKVMN / SAKT / AKT the prediction **responds to elapsed time** — which is
exactly the property the Phase-1.5 control tests (PAPER_PLAN.md E2b).

We reuse pykt's bucketing verbatim (`round(log2(gap_minutes + 1))`, timestamps
in ms) so training and inference are consistent, and wrap the pykt DKTForget
model for the evaluation harness.

Interface: .update(...) appends (concept, response, timestamp); .retrievability(
student, concept, at_time) recomputes a time-aware pass and returns P(correct).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from pykt.models.dkt_forget import DKTForget

logger = logging.getLogger(__name__)

MAX_SEQ = 200


# ── Gap bucketing (verbatim from pykt DktForgetDataset.calC / .log2) ──────────

def _log2(t: float) -> int:
    return round(math.log(t + 1, 2))


def _to_ms(ts) -> int:
    """datetime / pandas Timestamp / ISO string → epoch milliseconds (int)."""
    return int(pd.Timestamp(ts).value // 1_000_000)


def compute_gaps(concepts, ts_ms, num_rgap: int, num_sgap: int, num_pcount: int):
    """Per-position (rgap, sgap, pcount) buckets, clamped to the vocab sizes."""
    rg, sg, pc = [], [], []
    dlast: dict[int, int] = {}
    dcount: dict[int, int] = {}
    pret: Optional[int] = None
    for s, t in zip(concepts, ts_ms):
        s = int(s); t = int(t)
        cur_r = 0 if s not in dlast else _log2((t - dlast[s]) / 1000 / 60) + 1
        dlast[s] = t
        rg.append(min(max(cur_r, 0), num_rgap - 1))

        cur_s = 0 if pret is None else _log2((t - pret) / 1000 / 60) + 1
        pret = t
        sg.append(min(max(cur_s, 0), num_sgap - 1))

        dcount.setdefault(s, 0)
        pc.append(min(_log2(dcount[s]), num_pcount - 1))
        dcount[s] += 1
    return rg, sg, pc


# ── Sequence builder ──────────────────────────────────────────────────────────

def _build_sequences(df, label_to_idx, max_seq_len=MAX_SEQ):
    df = df.sort_values(["student_id", "timestamp"])
    seqs = []
    for _, grp in df.groupby("student_id", sort=False):
        grp = grp.sort_values("timestamp")
        q = [label_to_idx.get(l, 0) for l in grp["concept_label"]][-max_seq_len:]
        r = grp["correct"].astype(int).tolist()[-max_seq_len:]
        t = [_to_ms(x) for x in grp["timestamp"]][-max_seq_len:]
        if len(q) < 2:
            continue
        seqs.append((q, r, t))
    return seqs


# ── Training ──────────────────────────────────────────────────────────────────

def train_dkt_forget(
    df, label_to_idx, n_concepts=101, emb_size=64, dropout=0.2,
    n_epochs=20, batch_size=64, lr=1e-3, device=None,
):
    """Train pykt DKT-Forget; returns (model, gap_config) where gap_config holds
    the num_rgap/num_sgap/num_pcount vocab sizes used for the gap embeddings."""
    device = device or torch.device("cpu")
    seqs = _build_sequences(df, label_to_idx)

    # First pass with generous vocab to measure the max buckets, then fix sizes.
    BIG = 64
    max_r = max_s = max_p = 0
    for q, r, t in seqs:
        rg, sg, pc = compute_gaps(q, t, BIG, BIG, BIG)
        max_r = max(max_r, max(rg)); max_s = max(max_s, max(sg)); max_p = max(max_p, max(pc))
    num_rgap, num_sgap, num_pcount = max_r + 2, max_s + 2, max_p + 2
    gap_cfg = {"num_rgap": num_rgap, "num_sgap": num_sgap, "num_pcount": num_pcount}
    logger.info("DKT-Forget gap vocab: rgap=%d sgap=%d pcount=%d", num_rgap, num_sgap, num_pcount)

    model = DKTForget(num_c=n_concepts, num_rgap=num_rgap, num_sgap=num_sgap,
                      num_pcount=num_pcount, emb_size=emb_size, dropout=dropout,
                      emb_type="qid").to(device)
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.BCELoss()
    logger.info("Training DKT-Forget on %s (%d students) …", device, len(seqs))

    for epoch in range(1, n_epochs + 1):
        model.train()
        idx = torch.randperm(len(seqs)).tolist()
        ep_loss, n_steps = 0.0, 0
        for start in range(0, len(idx), batch_size):
            batch = [seqs[i] for i in idx[start:start + batch_size]]
            qs, rs, gin, gsh, tgts = [], [], {"r": [], "s": [], "p": []}, {"r": [], "s": [], "p": []}, []
            for q, r, t in batch:
                rg, sg, pc = compute_gaps(q, t, num_rgap, num_sgap, num_pcount)
                qs.append(torch.tensor(q[:-1]));  rs.append(torch.tensor(r[:-1]))
                tgts.append(torch.tensor(r[1:], dtype=torch.float32))
                gin["r"].append(torch.tensor(rg[:-1])); gin["s"].append(torch.tensor(sg[:-1])); gin["p"].append(torch.tensor(pc[:-1]))
                gsh["r"].append(torch.tensor(rg[1:]));  gsh["s"].append(torch.tensor(sg[1:]));  gsh["p"].append(torch.tensor(pc[1:]))
            qn  = pad_sequence(qs, batch_first=True).to(device)
            rn  = pad_sequence(rs, batch_first=True).to(device)
            tgt = pad_sequence(tgts, batch_first=True).to(device)
            qshft = pad_sequence([torch.tensor(b[0][1:]) for b in batch], batch_first=True).to(device)
            def pad(d, k): return pad_sequence(d[k], batch_first=True).to(device)
            dgaps = {"rgaps": pad(gin, "r"), "sgaps": pad(gin, "s"), "pcounts": pad(gin, "p"),
                     "shft_rgaps": pad(gsh, "r"), "shft_sgaps": pad(gsh, "s"), "shft_pcounts": pad(gsh, "p")}
            lens = torch.tensor([len(b[0]) - 1 for b in batch], device=device)
            mask = torch.arange(qn.shape[1], device=device).unsqueeze(0) < lens.unsqueeze(1)

            y = model(qn, rn, dgaps)                                    # (B, T, num_c)
            yq = y.gather(-1, qshft.unsqueeze(-1)).squeeze(-1)          # predict next concept
            loss = crit(yq[mask].clamp(1e-6, 1 - 1e-6), tgt[mask])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); n_steps += 1
        if epoch % 5 == 0 or epoch == 1:
            logger.info("  DKT-Forget epoch %2d/%d  loss=%.4f", epoch, n_epochs, ep_loss / n_steps)

    model.eval()
    return model, gap_cfg


# ── Harness wrapper ────────────────────────────────────────────────────────────

class DKTForgetScheduler:
    """Time-aware harness wrapper: retrievability recomputes gaps at `at_time`."""

    def __init__(self, model, label_to_idx, gap_cfg, device=None):
        self.device = device or torch.device("cpu")
        self.model = model.eval().to(self.device)
        self.label_to_idx = label_to_idx
        self.num_rgap = gap_cfg["num_rgap"]; self.num_sgap = gap_cfg["num_sgap"]; self.num_pcount = gap_cfg["num_pcount"]
        self._hist: dict[int, list[tuple[int, int, int]]] = {}   # (concept_idx, response, ts_ms)

    def update(self, student_id, concept_label, correct, rt_ms, timestamp):
        q = self.label_to_idx.get(concept_label, 0)
        self._hist.setdefault(student_id, []).append((q, int(correct), _to_ms(timestamp)))

    def retrievability(self, student_id, concept_label, at_time):
        cnew = self.label_to_idx.get(concept_label, 0)
        hist = self._hist.get(student_id, [])[-MAX_SEQ:]
        if not hist:
            return 0.5
        concepts = [h[0] for h in hist] + [cnew]
        ts       = [h[2] for h in hist] + [_to_ms(at_time)]
        rg, sg, pc = compute_gaps(concepts, ts, self.num_rgap, self.num_sgap, self.num_pcount)
        L = len(hist)
        q = torch.tensor([[h[0] for h in hist]], dtype=torch.long, device=self.device)
        r = torch.tensor([[h[1] for h in hist]], dtype=torch.long, device=self.device)
        def tt(lst): return torch.tensor([lst], dtype=torch.long, device=self.device)
        dgaps = {"rgaps": tt(rg[:L]), "sgaps": tt(sg[:L]), "pcounts": tt(pc[:L]),
                 "shft_rgaps": tt(rg[1:L + 1]), "shft_sgaps": tt(sg[1:L + 1]), "shft_pcounts": tt(pc[1:L + 1])}
        with torch.no_grad():
            y = self.model(q, r, dgaps)                    # (1, L, num_c)
        return float(y[0, L - 1, cnew].clamp(0.0, 1.0))
