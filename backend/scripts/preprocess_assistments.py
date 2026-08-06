#!/usr/bin/env python
"""
Command-line entry point for the ASSISTments 2009-2010 preprocessing pipeline.

Usage (from backend/):
    python scripts/preprocess_assistments.py
    python scripts/preprocess_assistments.py --force-download
    python scripts/preprocess_assistments.py --data-dir /custom/path
"""

import argparse
import logging
import sys
from pathlib import Path

# Resolve backend/ root regardless of where the script is invoked from.
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_ROOT))

from src.data_processing.assistments import preprocess


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    _configure_logging()

    parser = argparse.ArgumentParser(
        description="Download and preprocess the ASSISTments 2009-2010 SkillBuilder dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_BACKEND_ROOT / "data",
        help="Root data directory containing raw/ and processed/ sub-directories "
             "(default: backend/data/).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download the raw file even if it already exists.",
    )
    args = parser.parse_args()

    df = preprocess(data_dir=args.data_dir, force_download=args.force_download)

    print("\n── Output preview (first 3 rows) ────────────────────────────────────")
    print(df.head(3).to_string(index=False))
    print("\n── Schema ───────────────────────────────────────────────────────────")
    print(df.dtypes.to_string())
    print(f"\n── Saved to: {args.data_dir / 'processed' / 'assistments_interactions.csv'}")
    print(f"   {len(df):,} interactions  |  "
          f"{df['student_id'].nunique():,} students  |  "
          f"{df['concept_id'].nunique():,} concepts")


if __name__ == "__main__":
    main()
