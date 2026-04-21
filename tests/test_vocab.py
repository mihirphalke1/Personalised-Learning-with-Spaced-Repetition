from __future__ import annotations

import pandas as pd

from prism.data.vocab import build_concept_vocab


def test_vocab_sequential_ids():
    assist = pd.DataFrame({"skill_id": [2, 1, 2]})
    duolingo = pd.DataFrame({"lexeme_id": ["b", "a", "b"]})
    vocab = build_concept_vocab(assist, duolingo)

    assist_ids = list(vocab["assistments"].values())
    duolingo_ids = list(vocab["duolingo"].values())
    all_ids = assist_ids + duolingo_ids

    assert sorted(all_ids) == list(range(len(all_ids)))

