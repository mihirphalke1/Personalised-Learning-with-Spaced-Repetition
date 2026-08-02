#!/usr/bin/env python
"""
Sanity-check script for the MemoryModel module.

Demonstrates:
  1. Cold-start initialisation from population statistics.
  2. How a single correct / incorrect answer sets initial stability.
  3. Retrievability decay over time for two contrasting concepts.
  4. How multiple reviews grow stability (spaced-repetition effect).
  5. A quick fit over the full interaction history and summary for one student.

Run from backend/ with the venv active:
    python scripts/sanity_check_memory.py
"""

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import pandas as pd
from src.memory.memory_model import MemoryModel, MemoryParams


def _bar(r: float, width: int = 35) -> str:
    filled = round(r * width)
    return "█" * filled + "░" * (width - filled)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-8s  %(message)s",
                        datefmt="%H:%M:%S")

    df = pd.read_csv(_BACKEND / "data" / "processed" / "assistments_interactions.csv")

    # ── 1. Build model from population stats only (no history replay) ─────
    model = MemoryModel.from_interactions(df, fit_history=False)
    print(f"\n{'═'*60}")
    print("  MemoryModel — population-level initialisation")
    print(f"{'═'*60}")
    print(f"  Concepts tracked : {len(model.concept_labels)}")

    # ── 2. Cold-start state for two concepts ──────────────────────────────
    easy   = "Multiplication and Division Integers"   # mean_accuracy ≈ 0.79
    hard   = "Circle Graph"                           # mean_accuracy ≈ 0.52

    for label in (easy, hard):
        state = model.get_state(99_001, label)
        stats = model._get_stats(label)
        print(f"\n  Concept : {label}")
        print(f"  Pop. accuracy   : {stats.mean_accuracy:.2f}  →  D₀ = {state.difficulty:.2f}")
        print(f"  Initial S (days): {state.stability:.2f}  (before any answer)")

    # ── 3. Single-interaction decay curves ───────────────────────────────
    STUDENT = 99_002
    T0      = datetime(2025, 1, 1, tzinfo=timezone.utc)
    DAYS    = [0, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 30]

    for label, rt_ms in [(easy, 12_000), (hard, 55_000)]:
        # Fresh student, correct answer
        model_fresh = MemoryModel.from_interactions(df, fit_history=False)
        state = model_fresh.update(STUDENT, label, correct=1, rt_ms=rt_ms, timestamp=T0)

        print(f"\n{'─'*60}")
        print(f"  Concept  : {label}")
        print(f"  After 1st correct answer  →  S = {state.stability:.2f}d, D = {state.difficulty:.2f}")
        print(f"  Retrievability decay (R = exp(−ln2·t/S)):")
        print(f"  {'t':>7s}  {'R':>6s}  bar")
        for d in DAYS:
            t = T0 + timedelta(days=d)
            R = model_fresh.retrievability(STUDENT, label, at_time=t)
            print(f"  {d:>5.1f}d   {R:.3f}  {_bar(R)}")

        # Same concept, incorrect answer
        model_fail = MemoryModel.from_interactions(df, fit_history=False)
        state_fail = model_fail.update(STUDENT, label, correct=0, rt_ms=rt_ms, timestamp=T0)
        print(f"\n  After 1st WRONG answer   →  S = {state_fail.stability:.2f}d, D = {state_fail.difficulty:.2f}")
        t1 = T0 + timedelta(days=1)
        R1 = model_fail.retrievability(STUDENT, label, at_time=t1)
        print(f"  R at 1 day = {R1:.3f}  (reviews needed soon)")

    # ── 4. Spaced-repetition growth across multiple reviews ───────────────
    print(f"\n{'═'*60}")
    print("  Stability growth across 5 reviews (spacing effect)")
    print(f"{'═'*60}")
    model_multi = MemoryModel.from_interactions(df, fit_history=False)
    concept = "Equation Solving Two or Fewer Steps"  # mean_accuracy ≈ 0.65
    STUDENT2 = 99_003

    review_schedule = [
        (0,  True,  40_000),   # day 0  — first encounter, correct
        (2,  True,  35_000),   # day 2  — review just before forgetting
        (5,  True,  30_000),   # day 5
        (12, True,  25_000),   # day 12 — spacing bonus kicks in (lower R)
        (25, False, 60_000),   # day 25 — miss! wrong answer
        (26, True,  28_000),   # day 26 — rescue review
    ]

    print(f"\n  Concept: {concept}")
    print(f"  {'Day':>5s}  {'Answer':>8s}  {'R at review':>12s}  {'S before':>10s}  {'S after':>10s}")
    print(f"  {'---':>5s}  {'------':>8s}  {'-----------':>12s}  {'--------':>10s}  {'---------':>10s}")

    for day, correct, rt_ms in review_schedule:
        t = T0 + timedelta(days=day)
        state_before = model_multi.get_state(STUDENT2, concept)
        R_at_review  = model_multi.retrievability(STUDENT2, concept, at_time=t)
        new_state    = model_multi.update(STUDENT2, concept, correct=correct,
                                          rt_ms=rt_ms, timestamp=t)
        print(f"  {day:>5d}  {'✓ right' if correct else '✗ wrong':>8s}"
              f"  {R_at_review:>12.3f}  {state_before.stability:>10.2f}d"
              f"  {new_state.stability:>10.2f}d")

    # ── 5. History fit on a real student ─────────────────────────────────
    print(f"\n{'═'*60}")
    print("  Fitted states — most-active student in the dataset")
    print(f"{'═'*60}")
    most_active = df.groupby("student_id")["correct"].count().idxmax()
    model_fit = MemoryModel.from_interactions(df, fit_history=True)
    summary   = model_fit.student_summary(most_active)

    if not summary.empty:
        print(f"  Student {most_active} ({len(summary)} concepts reviewed):\n")
        print(f"  {'concept_label':<45s}  {'S':>7s}  {'D':>6s}  {'R_now':>7s}  {'#rev':>5s}")
        print(f"  {'-'*45}  {'-------':>7s}  {'------':>6s}  {'-------':>7s}  {'-----':>5s}")
        for _, row in summary.iterrows():
            label = row["concept_label"][:44]
            print(f"  {label:<45s}  {row['stability_days']:>6.1f}d"
                  f"  {row['difficulty']:>6.2f}  {row['retrievability']:>7.3f}"
                  f"  {row['n_reviews']:>5d}")

    print(f"\n{'═'*60}\n")


if __name__ == "__main__":
    main()
