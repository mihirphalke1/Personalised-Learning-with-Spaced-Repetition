from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd


def _tokenize_header_kv(header_line: str) -> dict[str, str]:
    """
    Parses a header line after '#', expected to contain `key:value` tokens.
    """
    s = header_line.lstrip("#").strip()
    out: dict[str, str] = {}
    # Example patterns we support:
    # user:1234 days:12.3 session:review countries:MX client:ios
    # key:value key:value ...
    for tok in s.split():
        if ":" not in tok:
            continue
        k, v = tok.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def _lang_suffix_from_path(path: str) -> str:
    base = os.path.basename(path)
    # File name usually looks like en_es.slam.<date>.train
    left = base.split("_")[0]
    if len(left) >= 2:
        return left[-2:]
    return left


def _parse_instance_line(line: str) -> tuple[str, float]:
    """
    Extracts (lexeme_token_for_vocab, p_recall) from a lexeme line.

    Handles multiple SLAM variants:
    - `lexeme_id p_recall`
    - `lexeme_id lexeme_string ... p_recall` (we take the last token as p_recall)
    """
    toks = line.split()
    if len(toks) < 2:
        raise ValueError(f"Cannot parse lexeme line: {line}")

    # p_recall: try last token first.
    p_recall = None
    for cand in (toks[-1], toks[1]):
        try:
            f = float(cand)
            if 0.0 <= f <= 1.0:
                p_recall = f
                break
        except ValueError:
            continue
    if p_recall is None:
        # Fallback: last token as float regardless.
        p_recall = float(toks[-1])

    # lexeme token for vocab:
    # If the second token is non-numeric, treat it as a lexeme string.
    lexeme_token = toks[0]
    if len(toks) >= 2:
        try:
            float(toks[1])
            # tokens[1] numeric => format probably lexeme_id p_recall
            lexeme_token = toks[0]
        except ValueError:
            # tokens[1] non-numeric => format probably has lexeme string as second token
            lexeme_token = toks[1]
    return lexeme_token, float(p_recall)


def _synthetic_duolingo() -> pd.DataFrame:
    # Minimal synthetic data exercising:
    # - delta_t_days first-occurrence NaN
    # - review vs non-review mapping
    base_days = [10.0, 11.0, 15.0, 16.0]
    rows = [
        {"user_id": "user1_en", "days": base_days[0], "session_type": "review", "countries": "MX", "client": "ios", "lexeme_id": "hola_en", "p_recall": 1.0},
        {"user_id": "user1_en", "days": base_days[1], "session_type": "practice", "countries": "MX", "client": "ios", "lexeme_id": "hola_en", "p_recall": 0.0},
        {"user_id": "user1_en", "days": base_days[2], "session_type": "review", "countries": "MX", "client": "ios", "lexeme_id": "adios_en", "p_recall": 1.0},
        {"user_id": "user1_en", "days": base_days[3], "session_type": "practice", "countries": "MX", "client": "ios", "lexeme_id": "hola_en", "p_recall": 1.0},
        {"user_id": "user2_en", "days": 5.0, "session_type": "review", "countries": "US", "client": "android", "lexeme_id": "hola_en", "p_recall": 0.0},
    ]
    return pd.DataFrame(rows)


def load_and_parse_duolingo_slam(
    path: str | None,
    *,
    synthetic: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Parses a Duolingo SLAM .train file into an analysis-ready DataFrame.
    Returns (df, info_dict).
    """
    info: dict[str, Any] = {"warnings": []}

    if synthetic or path is None:
        df = _synthetic_duolingo()
        lang_suffix = "en"
        # delta_t_days and aggregates will be computed below.
    else:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        lang_suffix = _lang_suffix_from_path(path)

        rows: list[dict[str, Any]] = []
        current_header: dict[str, str] | None = None
        header_user: str | None = None

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    current_header = None
                    header_user = None
                    continue
                if line.startswith("#"):
                    current_header = _tokenize_header_kv(line)
                    # session key can be `session` or `session_type`
                    # user can be `user` or `user_id`
                    if "user_id" in current_header:
                        header_user = current_header["user_id"]
                    elif "user" in current_header:
                        header_user = current_header["user"]
                    else:
                        # Fallback to substring approach used by NYUCCL code.
                        # Example reference: line[7:15] + lang_suffix
                        header_user = line[7:15] + lang_suffix
                    continue

                if current_header is None:
                    # Skip stray lines until we see a header.
                    continue

                # Parse lexeme line.
                try:
                    lexeme_token, p_recall = _parse_instance_line(line)
                except ValueError:
                    continue

                days_raw = current_header.get("days")
                if days_raw is None:
                    # Some variants may use `time` for the day value; as a fallback, skip.
                    continue
                try:
                    days = float(days_raw)
                except ValueError:
                    continue

                session_type = (
                    current_header.get("session_type")
                    or current_header.get("session")
                    or current_header.get("sessionType")
                    or ""
                )
                countries = current_header.get("countries") or ""
                client = current_header.get("client") or ""

                # Concept lexeme id: normalized lexeme token with language suffix.
                # This mirrors NYUCCL processing where token is normalized and suffixed.
                lexeme_id = str(lexeme_token).lower() + "_" + lang_suffix

                rows.append(
                    {
                        "user_id": str(header_user),
                        "days": days,
                        "lexeme_id": lexeme_id,
                        "p_recall": float(p_recall),
                        "session_type": session_type,
                        "countries": countries,
                        "client": client,
                    }
                )

        df = pd.DataFrame(rows)

        info["parsed_rows"] = int(len(df))
        if len(df) == 0:
            info["warnings"].append("Parsed duolingo file produced 0 rows; check file format assumptions.")

    # Core schema requested by the phase spec.
    required_cols = ["user_id", "days", "lexeme_id", "p_recall", "session_type", "countries", "client"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Duolingo DataFrame missing required columns: {missing}")

    print("Duolingo clean parse input shape:", df.shape)
    print("Duolingo null counts (top):")
    print(df.isna().sum().sort_values(ascending=False).head(20))
    print("Duolingo first 5 rows:")
    print(df.head(5).to_string(index=False))
    print("Duolingo p_recall distribution (describe):")
    print(df["p_recall"].describe().to_string())

    # Map session_type to is_review.
    df["is_review"] = (df["session_type"].astype(str) == "review").astype(int)

    # delta_t_days: days since this lexeme was last seen by this user.
    # We sort by (user_id, days) and stable tie-break by input order.
    df = df.reset_index(drop=True)
    df["_row_order"] = np.arange(len(df))
    df = df.sort_values(["user_id", "days", "_row_order"], kind="mergesort")
    df["prev_days_lexeme"] = df.groupby(["user_id", "lexeme_id"])["days"].shift(1)
    df["delta_t_days"] = df["days"] - df["prev_days_lexeme"]

    # Step 4: distribution of delta_t_days (requested).
    delta_desc = pd.to_numeric(df["delta_t_days"], errors="coerce").describe()
    info["delta_t_days_distribution"] = delta_desc.to_dict()
    print("Duolingo delta_t_days distribution (describe):")
    print(delta_desc.to_string())

    # Per-user per-lexeme aggregates computed causally up to the current row.
    g = df.groupby(["user_id", "lexeme_id"], sort=False)
    df["n_attempts"] = g.cumcount() + 1
    df["n_correct"] = g["p_recall"].transform(lambda s: (s >= 0.5).cumsum())
    df["last_seen_days"] = df["prev_days_lexeme"]

    # Clean schema output.
    keep_cols = [
        "user_id",
        "days",
        "delta_t_days",
        "lexeme_id",
        "p_recall",
        "session_type",
        "is_review",
        "countries",
        "client",
        "n_attempts",
        "n_correct",
        "last_seen_days",
    ]
    df = df[keep_cols].copy()
    # At this point df is already sorted by (user_id, days, input order) from the delta_t_days computation.
    return df.reset_index(drop=True), info

