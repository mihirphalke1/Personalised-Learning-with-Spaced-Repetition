from __future__ import annotations

import numpy as np

from prism.data.duolingo_slam import load_and_parse_duolingo_slam


def test_synthetic_duolingo_delta_t_days_and_review_flag():
    df, info = load_and_parse_duolingo_slam(path=None, synthetic=True)

    assert "delta_t_days" in df.columns
    assert "is_review" in df.columns

    # First occurrence of each (user_id, lexeme_id) should have NaN delta_t_days.
    first = df.sort_values(["user_id", "days"]).groupby(["user_id", "lexeme_id"]).head(1)
    assert np.isnan(first["delta_t_days"]).all()

    # Ensure review mapping works for known synthetic rows.
    # In synthetic_duolingo, there are at least one review session.
    assert df["is_review"].sum() >= 1

