from __future__ import annotations

from typing import Any

import pandas as pd


def build_concept_vocab(assistments_df: pd.DataFrame, duolingo_df: pd.DataFrame) -> dict[str, Any]:
    """
    Builds a unified concept vocabulary mapping:
      - assistments: skill_id -> concept_id
      - duolingo: lexeme_id -> concept_id

    concept_id is sequential starting from 0.
    """
    vocab: dict[str, Any] = {"assistments": {}, "duolingo": {}}

    assist_skills = sorted(assistments_df["skill_id"].dropna().unique().tolist())
    concept_id = 0
    for sid in assist_skills:
        vocab["assistments"][str(sid)] = concept_id
        concept_id += 1

    duolingo_lexemes = sorted(duolingo_df["lexeme_id"].dropna().unique().tolist())
    for lex in duolingo_lexemes:
        vocab["duolingo"][str(lex)] = concept_id
        concept_id += 1

    return vocab


def summarize_concept_sources(vocab: dict[str, Any]) -> dict[str, Any]:
    assist_map: dict[str, int] = vocab.get("assistments", {})
    duolingo_map: dict[str, int] = vocab.get("duolingo", {})

    assist_keys = set(assist_map.keys())
    duolingo_keys = set(duolingo_map.keys())
    overlap_keys = sorted(assist_keys.intersection(duolingo_keys))

    return {
        "assistments_concepts": len(assist_map),
        "duolingo_concepts": len(duolingo_map),
        "overlap_concept_keys_count": len(overlap_keys),
        "overlap_concept_keys_sample": overlap_keys[:25],
    }

