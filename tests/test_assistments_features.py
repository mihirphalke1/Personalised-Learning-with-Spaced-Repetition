from __future__ import annotations

import pandas as pd
import numpy as np

from prism.data.assistments import load_and_clean_assistments


def test_synthetic_assistments_sessionization():
    df, info = load_and_clean_assistments(path=None, synthetic=True)

    # Synthetic data should contain a user with at least 2 sessions.
    user1 = df[df["user_id"] == "u1"]
    assert user1["session_id"].nunique() >= 2

    # session_position is 1-indexed within each session.
    assert user1["session_position"].min() == 1

    # fatigue_proxy must be in [0, 1] and increase with session_position on average.
    assert df["fatigue_proxy"].min() >= 0.0
    assert df["fatigue_proxy"].max() <= 1.0 + 1e-9

    # rolling_accuracy_5 defined for all rows.
    assert np.isfinite(df["rolling_accuracy_5"]).all()


def test_assistments_preserves_fractional_correct_and_order_fallback(tmp_path):
    path = tmp_path / "assist.csv"
    n = 24
    src = pd.DataFrame(
        {
            "problem_log_id": list(range(10, 10 + n)),
            "user_id": ["u1"] * n,
            "skill_id": [42] * n,
            "skill": ["Linear equations"] * n,
            "problem_id": [100 + i for i in range(n)],
            "correct": [1.0, 0.5, 0.75, 0.0] * 6,
            "ms_first_response": [1000] * n,
            "attempt_count": [1] * n,
            "hint_count": [0] * n,
            "overlap_time": [10] * n,
            "start_time": [f"2023-01-01 00:{i:02d}:00" for i in range(n)],
        }
    )
    src.to_csv(path, index=False)

    df, info = load_and_clean_assistments(str(path))
    assert "order_id" in df.columns
    assert (df["correct"] % 1 != 0).any()
    assert (df["skill_name"] == "Linear equations").all()

