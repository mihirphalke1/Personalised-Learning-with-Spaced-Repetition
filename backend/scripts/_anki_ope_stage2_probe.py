#!/usr/bin/env python
"""Stage-2 feasibility probe: can a deep KT model (DKT) even predict on Anki?

Trains DKT on the Anki collections and reports its prediction AUC + de-confounded
scheduling competence on the SAME eval rows Stage 1 used.  If Pred_AUC ≈ 0.5 the
KT-on-Anki setup is degenerate (data-shape mismatch) and the full 4-model Stage 2
is not worth the compute.
"""
from __future__ import annotations
import sys, logging
from pathlib import Path
_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))
import numpy as np, torch
from run_anki_ope import load_anki, add_state_features, replay_method, deconfound_and_score
from src.baselines.dkt import train_dkt, DKTScheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger()

df = add_state_features(load_anki(_BACKEND / "data/raw/anki_full", 15, 40_000))
labels = sorted(df["concept_label"].unique())
label_to_idx = {l: i + 1 for i, l in enumerate(labels)}     # 0 = pad
n_concepts = len(labels) + 1
log.info("n_concepts=%d  eval rows=%d", n_concepts, int(df["is_eval"].sum()))

model = train_dkt(df, label_to_idx, n_concepts=n_concepts, n_epochs=5, device=torch.device("cpu"))
sched = DKTScheduler(model, label_to_idx, device=torch.device("cpu"))
df["DKT"] = replay_method("DKT", sched, df)

te = df[df["is_eval"] == 1].copy()
te["y"] = te["correct"].astype(int)
te["DifficultyPrior"] = te["past_recall_rate"].values
res = deconfound_and_score(te, ["DKT", "DifficultyPrior"])
print("\n" + res.to_string(index=False))
print(f"\nDKT Pred_AUC vs DifficultyPrior 0.645 — degenerate if ≈0.5")
