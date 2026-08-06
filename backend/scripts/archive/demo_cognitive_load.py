#!/usr/bin/env python
"""
Demonstration of the CognitiveLoadEstimator.

Simulates a 20-item study session in three phases and prints how cognitive
load evolves over time.  Also fits and saves the estimator from the full
ASSISTments dataset if a saved artifact does not already exist.

Usage (from backend/ with venv active):
    python scripts/demo_cognitive_load.py

Flags:
    --refit     Force refit even if saved artifact exists
    --save PATH Where to save the fitted estimator (default results/cognitive_load_estimator.json)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import pandas as pd

from src.cognitive_load.estimator import CognitiveLoadEstimator


def _bar(v: float, width: int = 30) -> str:
    filled = round(v * width)
    color  = "░"
    if v >= 0.7:
        color = "█"
    elif v >= 0.45:
        color = "▓"
    else:
        color = "▒"
    return color * filled + "░" * (width - filled)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--refit",  action="store_true")
    p.add_argument("--save",   type=Path,
                   default=_BACKEND / "results" / "cognitive_load_estimator.json")
    return p.parse_args()


def _load_or_fit(save_path: Path, refit: bool) -> CognitiveLoadEstimator:
    if not refit and save_path.exists():
        logging.getLogger().info("Loading estimator from %s", save_path)
        return CognitiveLoadEstimator.load(save_path)

    data_path = _BACKEND / "data" / "processed" / "assistments_interactions.csv"
    logging.getLogger().info("Fitting estimator from %s", data_path)
    df = pd.read_csv(data_path)
    est = CognitiveLoadEstimator.fit(df)
    est.save(save_path)
    return est


def _print_weights(est: CognitiveLoadEstimator) -> None:
    w = est.weights
    feat_names = CognitiveLoadEstimator.FEATURE_NAMES
    print(f"\n{'═'*60}")
    print("  Fitted weights")
    print(f"{'═'*60}")
    print(f"  {'intercept':<22s}: {w[0]:+.4f}")
    for name, coef in zip(feat_names, w[1:]):
        print(f"  {name:<22s}: {coef:+.4f}")
    print()


def _run_session_demo(est: CognitiveLoadEstimator) -> None:
    """Simulate a 20-item session with three cognitive load phases."""

    # Each item: (concept_label, rt_ms, correct)
    # Phase 1 (1–7):  Easy warm-up — fast RT, mostly correct
    # Phase 2 (8–14): Middle working — medium RT, some errors
    # Phase 3 (15–20): Overload — slow RT, many errors
    session = [
        # Phase 1 — warm-up
        ("Addition Whole Numbers",            8_000,  1),
        ("Multiplication and Division",       9_500,  1),
        ("Subtraction Whole Numbers",         7_200,  1),
        ("Addition Whole Numbers",           10_000,  1),
        ("Fractions",                        12_000,  1),
        ("Multiplication and Division",      11_000,  1),
        ("Addition and Subtraction Integers", 13_500,  1),
        # Phase 2 — working through harder material
        ("Equation Solving Two or Fewer Steps", 22_000,  1),
        ("Equation Solving Two or Fewer Steps", 28_000,  0),   # error
        ("Percent Of",                          25_000,  1),
        ("Circle Graph",                        31_000,  0),   # error
        ("Equation Solving Two or Fewer Steps", 35_000,  1),
        ("Percent Of",                          29_000,  0),   # error
        ("Finding Percents",                    32_000,  1),
        # Phase 3 — overload
        ("Solving Systems of Linear Equations by Graphing", 65_000,  0),
        ("Write Linear Equation from Ordered Pairs",         72_000,  0),
        ("Solving Systems of Linear Equations by Graphing",  80_000,  0),
        ("Write Linear Equation from Ordered Pairs",         90_000,  1),
        ("Pattern Finding",                                  85_000,  0),
        ("Solving Systems of Linear Equations by Graphing",  95_000,  0),
    ]

    phase_labels = (
        ["Warm-up"] * 7 +
        ["Working"] * 7 +
        ["Overload"] * 6
    )

    est.reset()

    print(f"\n{'═'*60}")
    print("  Simulated Study Session — Cognitive Load Evolution")
    print(f"{'═'*60}")
    print(f"  {'#':>3}  {'Phase':<10}  {'Concept':<38}  {'RT':>7}  {'OK'}  "
          f"{'Load':>6}  Bar")
    print(f"  {'─'*3}  {'─'*10}  {'─'*38}  {'─'*7}  {'──'}  "
          f"{'─'*6}  {'─'*30}")

    prev_phase = None
    for i, ((label, rt, correct), phase) in enumerate(zip(session, phase_labels), start=1):
        if phase != prev_phase:
            print(f"  {'─'*3}  ── {phase} {'─'*(50)}")
            prev_phase = phase

        load = est.observe(label, rt, correct)
        ok   = "✓" if correct else "✗"
        rt_s = f"{rt/1000:.1f}s"
        lbl  = label[:37]
        print(f"  {i:>3}  {phase:<10}  {lbl:<38}  {rt_s:>7}  {ok}   "
              f"{load:.3f}  {_bar(load)}")

    state = est.session_state()
    print(f"\n  Session summary:")
    print(f"    Items reviewed    : {state.n_items}")
    print(f"    Rolling error rate: {state.rolling_error_rate:.2f}")
    print(f"    Final load        : {state.last_load:.3f}")
    print(f"{'═'*60}\n")


def _run_api_demo(est: CognitiveLoadEstimator) -> None:
    """Show the peek/estimate API — query without recording."""
    print(f"{'═'*60}")
    print("  Peek API — estimate() without recording")
    print(f"{'═'*60}")
    est.reset()
    # Record a few prior items to build session context
    for rt, ok in [(10_000, 1), (9_000, 1), (25_000, 0), (30_000, 0)]:
        est.observe("Equation Solving Two or Fewer Steps", rt, ok)

    concept = "Solving Systems of Linear Equations by Graphing"
    print(f"\n  After 4 items (2 errors), peeking at load for different RTs:")
    print(f"  Concept: {concept!r}")
    print(f"  {'RT':>8}  {'Load':>6}  Bar")
    print(f"  {'─'*8}  {'─'*6}  {'─'*30}")
    for rt_ms in [8_000, 20_000, 40_000, 70_000, 100_000]:
        load = est.estimate(concept, rt_ms)
        print(f"  {rt_ms/1000:>6.0f}s   {load:.3f}  {_bar(load)}")

    state = est.session_state()
    print(f"\n  Session n_items after peeks: {state.n_items}  (unchanged — estimate() is read-only)\n")
    print(f"{'═'*60}\n")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    est = _load_or_fit(args.save, args.refit)
    _print_weights(est)
    _run_session_demo(est)
    _run_api_demo(est)


if __name__ == "__main__":
    main()
