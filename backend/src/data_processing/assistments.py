"""
ASSISTments SkillBuilder 2009-2010 data pipeline.

Downloads the corrected-collapsed dataset from Google Drive, normalises it
into a single interaction schema, and saves a clean CSV to data/processed/.

Output schema (one row = one student–concept interaction):
  student_id          int     anonymised student identifier
  concept_id          int     integer-mapped knowledge-component (KC) id
  concept_label       str     human-readable KC name
  timestamp           str     ISO-8601 datetime inferred from order_id
  correct             int     1 = correct on first attempt, 0 = incorrect
  response_time_ms    float   ms until first response (imputed where invalid)
  prior_concept_count int     times this student has seen this KC before (0-indexed)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_GDRIVE_FILE_ID = "1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE"
_RAW_FILENAME   = "skill_builder_data_corrected_collapsed.csv"
_OUT_FILENAME   = "assistments_interactions.csv"

# School year 2009-2010: order_id range maps to this window.
_TS_START = pd.Timestamp("2009-09-01")
_TS_END   = pd.Timestamp("2010-06-30")

# Plausible response-time window.
_RT_MIN_MS = 200          # faster than 200 ms is likely a recording artefact
_RT_MAX_MS = 30 * 60_000  # cap at 30 minutes


def _raw_path(data_dir: Path) -> Path:
    return data_dir / "raw" / _RAW_FILENAME


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

def download(data_dir: Path, force: bool = False) -> Path:
    """Download the raw CSV to data/raw/. Skips if already present."""
    dest = _raw_path(data_dir)
    if dest.exists() and not force:
        logger.info("Raw file already present → %s (skipping download)", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading ASSISTments 2009-2010 SkillBuilder dataset …")
    try:
        import gdown
        gdown.download(
            f"https://drive.google.com/uc?id={_GDRIVE_FILE_ID}",
            str(dest),
            quiet=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Automatic download failed: {exc}\n\n"
            "Manual steps:\n"
            "  1. Open https://drive.google.com/file/d/1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE\n"
            f"  2. Save as: {dest}"
        ) from exc

    logger.info("Download complete → %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _order_id_to_timestamp(order_id: pd.Series) -> pd.Series:
    """Map order_id (sequential, not a real timestamp) to ISO-8601 datetimes
    that span the 2009-2010 school year by linear interpolation."""
    oid = order_id.astype(float)
    lo, hi = oid.min(), oid.max()
    span_s = (_TS_END - _TS_START).total_seconds()
    offset_s = ((oid - lo) / (hi - lo) * span_s).round().astype("int64")
    ts = _TS_START + pd.to_timedelta(offset_s, unit="s")
    return ts.dt.strftime("%Y-%m-%dT%H:%M:%S")


def _clean_response_time(rt: pd.Series) -> pd.Series:
    """Return a float Series with out-of-range values set to NaN."""
    rt = rt.astype(float).copy()
    rt[(rt < _RT_MIN_MS) | (rt > _RT_MAX_MS)] = np.nan
    return rt


def _impute_response_time(rt: pd.Series, concept_id: pd.Series) -> pd.Series:
    """Fill NaN with per-concept median, then global median for any remainder."""
    rt = rt.copy()
    concept_median = rt.groupby(concept_id).transform("median")
    rt = rt.fillna(concept_median)
    rt = rt.fillna(rt.median())
    return rt.round(1)


def _build_concept_id_map(skill_ids: pd.Series) -> dict[str, int]:
    """Assign stable integer IDs to string skill_ids, sorted for reproducibility."""
    unique = sorted(skill_ids.dropna().astype(str).unique())
    return {sid: i for i, sid in enumerate(unique)}


# ─────────────────────────────────────────────────────────────────────────────
# Core processor
# ─────────────────────────────────────────────────────────────────────────────

def process(data_dir: Path) -> pd.DataFrame:
    """Load, clean, and normalise the raw ASSISTments CSV.

    Saves to data/processed/assistments_interactions.csv and returns the DataFrame.
    """
    raw = _raw_path(data_dir)
    if not raw.exists():
        raise FileNotFoundError(
            f"Raw file not found: {raw}\nRun download() or preprocess() first."
        )

    logger.info("Loading %s …", raw)
    df = pd.read_csv(raw, encoding="latin-1", low_memory=False)
    logger.info("Loaded %d rows × %d columns", *df.shape)

    # ── 1. Keep only original (non-scaffolding) problem attempts ──────────
    before = len(df)
    df = df[df["original"] == 1].copy()
    logger.info("original==1 filter: %d → %d rows", before, len(df))

    # ── 2. Drop rows with no skill annotation ─────────────────────────────
    before = len(df)
    df = df.dropna(subset=["skill_id", "skill_name"])
    df = df[df["skill_id"].astype(str).str.strip() != ""]
    logger.info("Skill filter: %d → %d rows", before, len(df))

    # ── 3. Keep only valid correctness labels ─────────────────────────────
    before = len(df)
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df[df["correct"].isin([0, 1])]
    logger.info("Valid correct label filter: %d → %d rows", before, len(df))

    # ── 4. Sort by order_id so cumcount reflects encounter ordering ────────
    df = df.sort_values("order_id").reset_index(drop=True)

    # ── 5. Build integer concept_id from string skill_id ──────────────────
    skill_id_str = df["skill_id"].astype(str).str.strip()
    concept_map  = _build_concept_id_map(skill_id_str)
    df["_concept_id"] = skill_id_str.map(concept_map)

    # ── 6. Assemble output schema ──────────────────────────────────────────
    out = pd.DataFrame({
        "student_id":   df["user_id"].astype(int),
        "concept_id":   df["_concept_id"].astype(int),
        "concept_label": df["skill_name"].astype(str).str.strip(),
        "timestamp":    _order_id_to_timestamp(df["order_id"]),
        "correct":      df["correct"].astype(int),
        "response_time_ms": _clean_response_time(df["ms_first_response"]),
        # opportunity_original counts only original-problem encounters.
        # Subtract 1 to get the count *before* the current row (0-indexed).
        "prior_concept_count": (
            pd.to_numeric(df["opportunity_original"], errors="coerce")
            .fillna(1)
            .astype(int) - 1
        ).clip(lower=0),
    })

    # Impute response times after the concept_id column is in place.
    out["response_time_ms"] = _impute_response_time(
        out["response_time_ms"], out["concept_id"]
    )

    # ── 7. Final dtype enforcement ─────────────────────────────────────────
    out = out.astype({
        "student_id":          "int32",
        "concept_id":          "int32",
        "correct":             "int8",
        "prior_concept_count": "int32",
        "response_time_ms":    "float32",
    })

    n_students  = out["student_id"].nunique()
    n_concepts  = out["concept_id"].nunique()
    logger.info(
        "Final dataset: %d interactions | %d students | %d concepts",
        len(out), n_students, n_concepts,
    )

    # ── 8. Save ────────────────────────────────────────────────────────────
    out_path = data_dir / "processed" / _OUT_FILENAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    logger.info("Saved → %s", out_path)

    # Persist the skill-id → concept-id mapping for downstream modules.
    map_path = data_dir / "processed" / "concept_id_map.csv"
    pd.DataFrame(
        {"skill_id_raw": list(concept_map.keys()), "concept_id": list(concept_map.values())}
    ).to_csv(map_path, index=False)
    logger.info("Concept-ID map saved → %s", map_path)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(data_dir: Path | str, force_download: bool = False) -> pd.DataFrame:
    """Download (if needed) then process. Returns the normalised DataFrame."""
    data_dir = Path(data_dir)
    download(data_dir, force=force_download)
    return process(data_dir)
