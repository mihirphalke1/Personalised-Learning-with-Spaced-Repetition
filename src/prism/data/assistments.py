from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd


def _normalize_colname(s: str) -> str:
    return s.strip().lower().replace(" ", "_")


def _find_first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized_to_original: dict[str, str] = {_normalize_colname(c): c for c in df.columns}
    for cand in candidates:
        if _normalize_colname(cand) in normalized_to_original:
            return normalized_to_original[_normalize_colname(cand)]
    return None


def _coerce_timestamp_series(series: pd.Series) -> pd.Series:
    """
    Attempts to parse a timestamp column robustly.

    Supported cases:
    - datetime-like strings
    - numeric epoch milliseconds/seconds
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    if pd.api.types.is_numeric_dtype(series):
        # Heuristic: values around ~1e12 are milliseconds since epoch.
        s_nonnull = series.dropna()
        if len(s_nonnull) == 0:
            return pd.to_datetime(series, errors="coerce")
        median_abs = float(np.nanmedian(np.abs(s_nonnull.values.astype(float))))
        unit = "ms" if median_abs > 1e11 else "s"
        return pd.to_datetime(series, errors="coerce", unit=unit, utc=True)

    # Strings
    return pd.to_datetime(series, errors="coerce", utc=True)


def _derive_session_id_from_timestamps(
    df_user_sorted: pd.DataFrame,
    *,
    user_col: str,
    ts_col: str,
    order_col: str,
    gap_threshold_s: float = 30 * 60,
) -> pd.Series:
    """
    Builds session ids for one user's sorted interactions.
    """
    ts = df_user_sorted[ts_col]
    # Order by provided order_id (spec), but session boundaries are time gaps.
    df_user_sorted = df_user_sorted.sort_values(order_col, kind="mergesort")
    ts_sorted = df_user_sorted[ts_col]
    gaps = ts_sorted.diff().dt.total_seconds()
    new_session = (gaps.isna()) | (gaps > gap_threshold_s)
    # Cumulative count of new_session yields session index per user.
    return new_session.cumsum().astype(int)


def _synthetic_assistments() -> pd.DataFrame:
    # Tiny but schema-faithful dataset for smoke tests and "synthetic_if_missing".
    # Includes a >30 minute time gap for user 1 so sessionization can be tested.
    base = pd.Timestamp("2020-01-01T00:00:00Z")
    rows: list[dict[str, Any]] = []
    order_id = 1

    def add(user_suffix: str, skill_id: int, correct: int, ms: int, hint: int, overlap_s: float, mins_from_start: int) -> None:
        nonlocal order_id
        rows.append(
            {
                "order_id": order_id,
                "user_id": user_suffix,
                "skill_id": skill_id,
                "skill_name": f"skill_{skill_id}",
                "problem_id": f"p{skill_id}_{order_id}",
                "correct": correct,
                "ms_first_response": ms,
                "attempt_count": 1,
                "hint_count": hint,
                "overlap_time": overlap_s,
                "timestamp": base + pd.Timedelta(minutes=mins_from_start),
            }
        )
        order_id += 1

    skill_id = 10

    # User u1: two sessions (gap > 30 min), 24 interactions total.
    for i in range(12):
        # First session: increasing order, small spacing.
        add(
            "u1",
            skill_id,
            correct=int(i % 3 != 0),
            ms=1000 + i * 100,
            hint=int(i % 4 == 0),
            overlap_s=10.0 + i,
            mins_from_start=i * 4,
        )
    for i in range(12):
        # Second session: start after a large gap; include out-of-range RTs to exercise clipping.
        add(
            "u1",
            skill_id,
            correct=int(i % 2 == 0),
            ms=400 if i == 1 else (500000 if i == 7 else 2000 + i * 50),
            hint=int(i % 5 == 0),
            overlap_s=12.0 + i * 0.8,
            mins_from_start=12 * 4 + 45 + i * 4,
        )

    # User u2: 12 interactions total (>=10), same skill to keep >=20 attempts after skill filtering.
    for i in range(12):
        add(
            "u2",
            skill_id,
            correct=int(i % 2 == 1),
            ms=800 if i == 2 else 1500 + i * 30,
            hint=int(i % 3 == 0),
            overlap_s=9.0 + i * 0.6,
            mins_from_start=i * 5 + 1,
        )

    return pd.DataFrame(rows)


def load_and_clean_assistments(
    path: str | None,
    *,
    synthetic: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Loads and cleans the ASSISTments SkillBuilder dataset.
    Returns (clean_df, info_dict).
    """
    info: dict[str, Any] = {"warnings": []}

    if synthetic or path is None:
        df_raw = _synthetic_assistments()
    else:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        # Kaggle dumps can be large; dtype inference is fine for initial load.
        df_raw = pd.read_csv(path)

    # Column mapping with reasonable fallbacks.
    order_col = _find_first_existing_column(df_raw, ["order_id", "problem_log_id", "problemlogid"])
    user_col = _find_first_existing_column(df_raw, ["user_id", "student_id"])
    skill_id_col = _find_first_existing_column(df_raw, ["skill_id"])
    skill_name_col = _find_first_existing_column(df_raw, ["skill_name", "skill"])
    problem_col = _find_first_existing_column(df_raw, ["problem_id"])
    correct_col = _find_first_existing_column(df_raw, ["correct"])
    ms_col = _find_first_existing_column(df_raw, ["ms_first_response"])
    hint_col = _find_first_existing_column(df_raw, ["hint_count"])
    attempt_col = _find_first_existing_column(df_raw, ["attempt_count"])
    overlap_col = _find_first_existing_column(df_raw, ["overlap_time"])

    # Timestamp candidates for session boundaries.
    ts_candidates = [
        "timestamp",
        "start_time",
        "date_time",
        "datetime",
        "activity_date",
        "time",
    ]
    ts_col = _find_first_existing_column(df_raw, ts_candidates)

    required = {
        "user_id": user_col,
        "skill_id": skill_id_col,
        "problem_id": problem_col,
        "correct": correct_col,
        "ms_first_response": ms_col,
        "attempt_count": attempt_col,
        "hint_count": hint_col,
        "overlap_time": overlap_col,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(f"Missing required columns in ASSISTments CSV: {missing}")

    if skill_name_col is None:
        info["warnings"].append("`skill_name`/`skill` not found; using `skill_id` string as `skill_name`.")
        df_raw["skill_name"] = df_raw[skill_id_col].astype(str)
        skill_name_col = "skill_name"

    # If order_id is absent in source, derive a stable interaction order.
    if order_col is None:
        # Prefer parsed timestamp if available, otherwise fallback to row index.
        fallback_ts = _find_first_existing_column(df_raw, ["start_time", "timestamp", "date_time", "datetime", "time"])
        if fallback_ts is not None:
            tmp_ts = _coerce_timestamp_series(df_raw[fallback_ts])
            if tmp_ts.notna().any():
                df_raw = df_raw.assign(_tmp_ts_order=tmp_ts)
                df_raw = df_raw.sort_values(["user_id", "_tmp_ts_order"], kind="mergesort").reset_index(drop=True)
                df_raw["order_id"] = np.arange(1, len(df_raw) + 1)
                df_raw.drop(columns=["_tmp_ts_order"], inplace=True, errors="ignore")
                order_col = "order_id"
                info["warnings"].append(
                    "Missing `order_id` in source; generated order from parsed timestamp."
                )
            else:
                df_raw["order_id"] = np.arange(1, len(df_raw) + 1)
                order_col = "order_id"
                info["warnings"].append(
                    "Missing `order_id` in source; generated order from row position."
                )
        else:
            df_raw["order_id"] = np.arange(1, len(df_raw) + 1)
            order_col = "order_id"
            info["warnings"].append(
                "Missing `order_id` in source; generated order from row position."
            )

    # Print debug info (as requested by phase spec).
    print("ASSISTments raw shape:", df_raw.shape)
    print("ASSISTments dtypes:")
    print(df_raw.dtypes.to_string())
    print("ASSISTments null counts:")
    print(df_raw.isna().sum().sort_values(ascending=False).head(20))
    print("ASSISTments first 5 rows:")
    print(df_raw.head(5).to_string(index=False))

    # Step 2: Basic dataset-level stats.
    unique_users = int(df_raw[user_col].nunique()) if user_col else 0
    unique_skills = int(df_raw[skill_id_col].nunique()) if skill_id_col else 0
    unique_problems = int(df_raw[problem_col].nunique()) if problem_col else 0
    info["raw_unique_users"] = unique_users
    info["raw_unique_skills"] = unique_skills
    info["raw_unique_problems"] = unique_problems

    info["raw_correct_distribution"] = (
        df_raw[correct_col].value_counts(dropna=False).to_dict() if correct_col else {}
    )

    ts_range: tuple[str, str] | None = None
    if ts_col is not None:
        ts_parsed_raw = _coerce_timestamp_series(df_raw[ts_col])
        nonnull_ratio = float(ts_parsed_raw.notna().mean())
        if nonnull_ratio >= 0.9:
            ts_min = ts_parsed_raw.min()
            ts_max = ts_parsed_raw.max()
            ts_range = (str(ts_min), str(ts_max))
            info["raw_timestamp_used"] = ts_col
            info["raw_timestamp_range"] = ts_range
        else:
            info["warnings"].append(
                f"Timestamp column `{ts_col}` parsed with only {nonnull_ratio:.2%} non-null; range not reported."
            )
    info["raw_timestamp_range"] = ts_range

    print("ASSISTments unique users:", unique_users)
    print("ASSISTments unique skills:", unique_skills)
    print("ASSISTments unique problems:", unique_problems)
    if ts_range is not None:
        print("ASSISTments timestamp range:", ts_range)
    else:
        print("ASSISTments timestamp range: not available.")
    print("ASSISTments correct/incorrect distribution:")
    print(df_raw[correct_col].value_counts(dropna=False).to_string())

    before_n = len(df_raw)

    # Remove rows where correct is null.
    df = df_raw.dropna(subset=[correct_col]).copy()
    info["dropped_correct_null_rows"] = int(before_n - len(df))

    # Clip ms_first_response and convert to seconds.
    ms = df[ms_col].astype(float)
    clipped_low = (ms < 500).sum()
    clipped_high = (ms > 300_000).sum()
    ms_clipped = ms.clip(lower=500, upper=300_000)
    df["response_time_s"] = (ms_clipped / 1000.0).astype(float)
    info["clipped_ms_first_response_low_count"] = int(clipped_low)
    info["clipped_ms_first_response_high_count"] = int(clipped_high)

    # Keep `correct` as a bounded float to preserve partial-credit labels.
    df["correct"] = pd.to_numeric(df[correct_col], errors="coerce").clip(lower=0.0, upper=1.0)
    df = df.dropna(subset=["correct"]).copy()
    df["attempt_count"] = df[attempt_col].astype(int)
    df["hint_count"] = df[hint_col].fillna(0).astype(float)

    # Normalize core columns.
    df = df.rename(
        columns={
            order_col: "order_id",
            user_col: "user_id",
            skill_id_col: "skill_id",
            skill_name_col: "skill_name",
            problem_col: "problem_id",
            overlap_col: "overlap_time",
        }
    )

    # Ensure overlap_time exists as numeric seconds.
    df["overlap_time"] = pd.to_numeric(df["overlap_time"], errors="coerce")

    # Filter users with fewer than 10 interactions.
    user_counts = df["user_id"].value_counts()
    keep_users = user_counts[user_counts >= 10].index
    removed_users = len(user_counts) - len(keep_users)
    df = df[df["user_id"].isin(keep_users)].copy()
    info["removed_users_below_10_interactions"] = int(removed_users)

    # Filter skills with fewer than 20 total attempts.
    skill_counts = df["skill_id"].value_counts()
    keep_skills = skill_counts[skill_counts >= 20].index
    removed_skills = len(skill_counts) - len(keep_skills)
    df = df[df["skill_id"].isin(keep_skills)].copy()
    info["removed_skills_below_20_attempts"] = int(removed_skills)

    # If user/skill filtering removed lots of data, note it.
    info["post_filter_rows"] = int(len(df))

    # Sessionization.
    if ts_col is not None:
        ts_parsed = _coerce_timestamp_series(df[ts_col])
        ts_parsed_nonnull_ratio = float(ts_parsed.notna().mean())
        if ts_parsed_nonnull_ratio >= 0.9:
            df["timestamp_parsed"] = ts_parsed
            info["timestamp_column_used"] = ts_col
            # Compute session_id within each user.
            session_ids = []
            for _, g in df.groupby("user_id", sort=False):
                sids = _derive_session_id_from_timestamps(
                    g,
                    user_col="user_id",
                    ts_col="timestamp_parsed",
                    order_col="order_id",
                )
                session_ids.append(sids)
            df["session_id"] = pd.concat(session_ids).sort_index().astype(int)
        else:
            info["warnings"].append(
                f"Timestamp column `{ts_col}` parsed with only {ts_parsed_nonnull_ratio:.2%} non-null; using fallback sessionization."
            )
            df["session_id"] = 0
    else:
        info["warnings"].append("No timestamp column found; using fallback sessionization (single session per user).")
        df["session_id"] = 0

    # Session position and within-session elapsed.
    df = df.sort_values(["user_id", "session_id", "order_id"], kind="mergesort")
    df["session_position"] = df.groupby(["user_id", "session_id"]).cumcount() + 1

    # session_elapsed_s: cumulative overlap_time up to previous interaction within session.
    # First interaction has elapsed 0 seconds.
    df["overlap_time"] = df["overlap_time"].fillna(0.0)
    shifted = df.groupby(["user_id", "session_id"])["overlap_time"].shift(1).fillna(0.0)
    df["session_elapsed_s"] = shifted.groupby([df["user_id"], df["session_id"]]).cumsum()

    # Rolling accuracy across sessions: rolling window 5 over chronological interactions per user.
    df = df.sort_values(["user_id", "order_id"], kind="mergesort")
    df["rolling_accuracy_5"] = (
        df.groupby("user_id")["correct"]
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Fatigue proxy within session.
    df["fatigue_proxy"] = 1.0 - np.exp(-df["session_position"].astype(float) / 20.0)
    df["fatigue_proxy"] = df["fatigue_proxy"].clip(0.0, 1.0)

    # Clean up unused columns.
    keep_cols = [
        "order_id",
        "user_id",
        "skill_id",
        "skill_name",
        "problem_id",
        "correct",
        "response_time_s",
        "attempt_count",
        "hint_count",
        "overlap_time",
        "session_id",
        "session_position",
        "session_elapsed_s",
        "rolling_accuracy_5",
        "fatigue_proxy",
    ]
    # Drop any other columns except those keep_cols exist.
    for c in list(df.columns):
        if c not in keep_cols:
            df.drop(columns=[c], inplace=True, errors="ignore")
    df = df[keep_cols].copy()

    # Step 3/4: Per-user and per-skill statistics for the report.
    if len(df) > 0:
        per_user = (
            df.groupby("user_id", sort=False)
            .agg(
                n_interactions=("order_id", "size"),
                n_unique_skills=("skill_id", "nunique"),
                avg_correctness=("correct", "mean"),
                avg_response_time_s=("response_time_s", "mean"),
                session_count=("session_id", "nunique"),
            )
            .reset_index()
        )
        info["per_user_stats_summary"] = {
            "n_users": int(per_user.shape[0]),
            "n_interactions_mean": float(per_user["n_interactions"].mean()),
            "n_interactions_median": float(per_user["n_interactions"].median()),
            "avg_correctness_mean": float(per_user["avg_correctness"].mean()),
            "avg_response_time_s_mean": float(per_user["avg_response_time_s"].mean()),
            "session_count_mean": float(per_user["session_count"].mean()),
        }

        per_skill = (
            df.groupby("skill_id", sort=False)
            .agg(
                n_attempts=("order_id", "size"),
                avg_correctness=("correct", "mean"),
                avg_response_time_s=("response_time_s", "mean"),
                n_unique_users=("user_id", "nunique"),
                avg_hint_usage=("hint_count", "mean"),
            )
            .reset_index()
        )
        info["per_skill_stats_summary"] = {
            "n_skills": int(per_skill.shape[0]),
            "n_attempts_mean": float(per_skill["n_attempts"].mean()),
            "avg_correctness_mean": float(per_skill["avg_correctness"].mean()),
            "avg_response_time_s_mean": float(per_skill["avg_response_time_s"].mean()),
            "avg_hint_usage_mean": float(per_skill["avg_hint_usage"].mean()),
        }

    return df.reset_index(drop=True), info

