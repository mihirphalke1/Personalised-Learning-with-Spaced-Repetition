#!/usr/bin/env python
"""
Preprocess the Duolingo HLR dataset (Settles & Meeder 2016) into the same
interaction schema used by the ASSISTments pipeline, so the existing harness,
MemoryModel, HLR and SM-2 run unchanged.

Key differences from ASSISTments (all handled here):
  * timestamps are REAL UNIX seconds (the whole point of this dataset)
  * the recall target is graded p_recall ∈ [0,1] → binarised at 0.5
  * "concepts" are lexemes (word forms); we use lexeme_id as concept_label
  * there is no response time → set to a constant so the RT factor is neutral

Scope controls (this is an exploratory "once" run, not the full 13M rows):
  * restrict to the single largest (learning_language, ui_language) pair
  * keep users with ≥ MIN_INTERACTIONS, subsample up to MAX_USERS

Input : scratchpad/duolingo.csv.gz   (settles.acl16.learning_traces.13m.csv.gz)
Output: backend/data/processed/duolingo_interactions.csv
        columns: student_id, concept_label, lemma, timestamp, correct,
                 response_time_ms, p_recall

Usage:
    python scripts/preprocess_duolingo.py /path/to/duolingo.csv.gz
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_BACKEND = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

MIN_INTERACTIONS = 8         # need enough history for an 80/20 warmup/test split
MAX_USERS        = 15_000    # subsample cap
CONST_RT_MS      = 10_000.0  # constant RT → neutral rt_factor
RECALL_THRESHOLD = 0.5       # p_recall ≥ 0.5 → "recalled"
CHUNK            = 1_000_000
SEED             = 42

_LEMMA_RE = re.compile(r"^[^/]*/([^<]+)")


def _lemma(lexeme_string: str) -> str:
    """Extract lemma from 'surface/lemma<pos>...'; fall back to whole string."""
    m = _LEMMA_RE.match(str(lexeme_string))
    return m.group(1) if m else str(lexeme_string)


def main() -> None:
    gz = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        _BACKEND.parent / "2add6351-7a21-4b90-8cf2-b49fc25aa516/scratchpad/duolingo.csv.gz")
    if not gz.exists():
        # fall back to scratchpad relative to cwd
        alt = Path.cwd() / "duolingo.csv.gz"
        gz = alt if alt.exists() else gz
    log.info("Reading %s", gz)

    usecols = ["p_recall", "timestamp", "delta", "user_id",
               "learning_language", "ui_language", "lexeme_id", "lexeme_string"]

    # Pass 1 — find the largest (learning_language, ui_language) pair.
    log.info("Pass 1: counting language pairs …")
    pair_counts: dict[tuple[str, str], int] = {}
    for chunk in pd.read_csv(gz, compression="gzip",
                             usecols=["learning_language", "ui_language"],
                             chunksize=CHUNK):
        vc = chunk.groupby(["learning_language", "ui_language"]).size()
        for (ll, ui), n in vc.items():
            pair_counts[(ll, ui)] = pair_counts.get((ll, ui), 0) + int(n)
    top_pair = max(pair_counts, key=pair_counts.__getitem__)
    log.info("Largest pair: learn=%s ui=%s  (%d rows)",
             top_pair[0], top_pair[1], pair_counts[top_pair])

    # Pass 2 — collect rows for that pair.
    log.info("Pass 2: collecting rows for the top pair …")
    parts = []
    for chunk in pd.read_csv(gz, compression="gzip", usecols=usecols,
                             chunksize=CHUNK):
        m = ((chunk["learning_language"] == top_pair[0]) &
             (chunk["ui_language"] == top_pair[1]))
        if m.any():
            parts.append(chunk.loc[m, ["p_recall", "timestamp", "user_id",
                                       "lexeme_id", "lexeme_string"]])
    df = pd.concat(parts, ignore_index=True)
    log.info("Collected %d rows, %d users, %d lexemes",
             len(df), df["user_id"].nunique(), df["lexeme_id"].nunique())

    # Subsample users with enough history.
    counts = df.groupby("user_id").size()
    eligible = counts[counts >= MIN_INTERACTIONS].index
    rng = np.random.default_rng(SEED)
    if len(eligible) > MAX_USERS:
        eligible = rng.choice(np.asarray(eligible), size=MAX_USERS, replace=False)
    df = df[df["user_id"].isin(set(eligible))].copy()
    log.info("After user filter/subsample: %d rows, %d users",
             len(df), df["user_id"].nunique())

    # Map to interaction schema.
    df["student_id"]    = df["user_id"].astype("category").cat.codes.astype(int)
    df["concept_label"] = df["lexeme_id"].astype(str)
    df["lemma"]         = df["lexeme_string"].map(_lemma)
    df["timestamp"]     = pd.to_datetime(df["timestamp"].astype("int64"),
                                         unit="s", utc=True).dt.strftime(
                                             "%Y-%m-%dT%H:%M:%S")
    df["p_recall"]         = df["p_recall"].astype(float)
    df["correct"]          = (df["p_recall"] >= RECALL_THRESHOLD).astype(int)
    df["response_time_ms"] = CONST_RT_MS

    out = df[["student_id", "concept_label", "lemma", "timestamp",
              "correct", "response_time_ms", "p_recall"]].sort_values(
                  ["student_id", "timestamp"]).reset_index(drop=True)

    dest = _BACKEND / "data/processed/duolingo_interactions.csv"
    out.to_csv(dest, index=False)
    log.info("Saved → %s", dest)
    log.info("Final: %d interactions, %d users, %d lexemes, recall rate %.3f",
             len(out), out["student_id"].nunique(),
             out["concept_label"].nunique(), out["correct"].mean())


if __name__ == "__main__":
    main()
