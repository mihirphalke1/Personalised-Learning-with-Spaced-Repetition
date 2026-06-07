#!/usr/bin/env python
"""
Demonstration of the SimulatedLearner.

Fits (or loads) the learner from the ASSISTments dataset, then runs a
multi-session simulation over 5 days to show:

  1. Cold-start responses (R=0) for concepts never seen before.
  2. Stability growth across repeated correct reviews.
  3. Forgetting: R drops between day-1 and day-3 sessions.
  4. Relearning: recovery after a partially-forgotten concept.

Usage (from backend/ with venv active):
    python scripts/demo_simulated_learner.py

Flags:
    --refit     Force refit even if saved artifact exists
    --save PATH Checkpoint path (default results/simulated_learner.json)
    --seed N    RNG seed (default 42)
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import pandas as pd

from src.reinforcement_learning.simulated_learner import SimulatedLearner


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--refit",  action="store_true")
    p.add_argument("--save",   type=Path,
                   default=_BACKEND / "results" / "simulated_learner.json")
    p.add_argument("--seed",   type=int, default=42)
    return p.parse_args()


def _load_or_fit(save_path: Path, refit: bool, seed: int) -> SimulatedLearner:
    log = logging.getLogger()
    df  = pd.read_csv(_BACKEND / "data" / "processed" / "assistments_interactions.csv")
    if not refit and save_path.exists():
        log.info("Loading simulated learner from %s", save_path)
        return SimulatedLearner.load(save_path, df=df, rng_seed=seed)
    log.info("Fitting simulated learner …")
    learner = SimulatedLearner.fit(df, rng_seed=seed)
    learner.save(save_path)
    return learner


def _bar(r: float, width: int = 24) -> str:
    if r <= 0:
        return "░" * width
    filled = round(r * width)
    return "█" * min(filled, width) + "░" * max(width - filled, 0)


def _print_params(learner: SimulatedLearner) -> None:
    p = learner.params
    print(f"\n{'═'*70}")
    print("  Fitted Parameters")
    print(f"{'═'*70}")
    print(f"  Accuracy model   P(correct|R) = σ({p.p_intercept:+.4f} + {p.p_r_weight:+.4f}·R)")
    print(f"    P(correct | R=0) = {1/(1+__import__('math').exp(-p.p_intercept)):.3f}")
    print(f"    P(correct | R=1) = {1/(1+__import__('math').exp(-p.p_intercept-p.p_r_weight)):.3f}")
    print(f"  RT model         log(rt/median) ~ Normal(μ, {p.rt_log_sigma:.4f}²)")
    print(f"    μ = {p.rt_intercept:+.4f} + {p.rt_r_weight:+.4f}·R + {p.rt_correct_weight:+.4f}·correct")
    print()


def _run_simulation(learner: SimulatedLearner) -> None:
    """Run a multi-session simulation: 3 sessions over 5 days."""

    T0 = datetime(2025, 1, 1, 9, 0, tzinfo=timezone.utc)

    # Session schedule: (session label, day offset, list of concepts to review)
    sessions = [
        ("Day 1 — Morning (cold start)",     0.0,   [
            "Addition Whole Numbers",
            "Fractions",
            "Multiplication and Division",
            "Equation Solving Two or Fewer Steps",
            "Percent Of",
        ]),
        ("Day 1 — Afternoon (same-session review)",  0.5 / 24, [
            "Addition Whole Numbers",          # just saw this → R≈1
            "Equation Solving Two or Fewer Steps",
        ]),
        ("Day 3 — Re-study (after forgetting)",      2.0,  [
            "Addition Whole Numbers",          # S≈2-4d, R moderately degraded
            "Fractions",
            "Equation Solving Two or Fewer Steps",
            "Percent Of",
        ]),
        ("Day 5 — Long-gap review",                  4.0,  [
            "Addition Whole Numbers",
            "Fractions",
            "Multiplication and Division",
        ]),
    ]

    learner.reset()
    print(f"\n{'═'*70}")
    print("  Multi-Session Simulation")
    print(f"{'═'*70}")
    fmt_hdr = ("  {:>3}  {:<45}  {:>5}  {:>2}  {:>7}  {:>6}→{:<6}  R-bar")
    print(fmt_hdr.format("#", "Concept", "R_pre", "OK", "RT", "S_pre", "S_post"))

    item_n = 0
    for session_label, day_offset, concepts in sessions:
        ts = T0 + timedelta(days=day_offset)
        print(f"\n  ── {session_label}  [{ts.strftime('%Y-%m-%d %H:%M')}]")

        for concept in concepts:
            item_n += 1
            # Show R before responding
            r_pre = learner.retrievability(concept, ts)
            resp  = learner.respond(concept, ts)
            ok    = "✓" if resp.correct else "✗"
            rt_s  = f"{resp.rt_ms/1000:.1f}s"
            lbl   = concept[:44]
            print(
                f"  {item_n:>3}  {lbl:<45}  {resp.r_before:.3f}  {ok}  "
                f"{rt_s:>7}  {resp.s_before:>5.2f}→{resp.s_after:<5.2f}  "
                f"{_bar(resp.r_before)}"
            )
            # Slight gap between items in same session
            ts += timedelta(minutes=3)

    # Summary of final memory state
    final_ts = T0 + timedelta(days=5.5)
    Rs = learner.all_retrievabilities(final_ts)
    print(f"\n{'═'*70}")
    print(f"  Final memory state at day 5.5 (all reviewed concepts):")
    print(f"  {'Concept':<45}  {'R':>6}  {'S':>8}  Bar")
    print(f"  {'─'*45}  {'─'*6}  {'─'*8}  {'─'*24}")
    for label, R in sorted(Rs.items(), key=lambda x: -x[1]):
        state = learner.memory_state(label)
        lbl   = label[:44]
        print(f"  {lbl:<45}  {R:.3f}  {state.stability:>6.2f}d  {_bar(R)}")
    print(f"{'═'*70}\n")


def _run_stability_growth_demo(learner: SimulatedLearner) -> None:
    """Show stability growth with repeated correct reviews."""
    print(f"{'═'*70}")
    print("  Stability growth — 6 reviews of one concept")
    print(f"{'═'*70}")

    concept = "Equation Solving Two or Fewer Steps"
    T0      = datetime(2025, 2, 1, 10, 0, tzinfo=timezone.utc)

    # Force correct responses by temporarily patching (for demonstration)
    rng_save = learner.rng
    learner.rng    = __import__('numpy').random.default_rng(999)
    learner.reset()

    review_days = [0, 2, 6, 15, 35, 80]
    print(f"\n  Concept: {concept!r}")
    print(f"  {'Day':>5}  {'R_pre':>6}  {'Outcome'}  {'RT':>7}  {'S_before':>8} → S_after")
    print(f"  {'─'*5}  {'─'*6}  {'─'*7}  {'─'*7}  {'─'*8}   {'─'*7}")

    for day in review_days:
        ts   = T0 + timedelta(days=day)
        resp = learner.respond(concept, ts)
        ok   = "✓ right" if resp.correct else "✗ wrong"
        print(
            f"  {day:>5}  {resp.r_before:.3f}  {ok}  "
            f"{resp.rt_ms/1000:>6.1f}s  {resp.s_before:>7.2f}d  → {resp.s_after:.2f}d"
        )

    learner.rng = rng_save
    print()
    print(f"{'═'*70}\n")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    learner = _load_or_fit(args.save, args.refit, args.seed)
    _print_params(learner)
    _run_simulation(learner)
    _run_stability_growth_demo(learner)


if __name__ == "__main__":
    main()
