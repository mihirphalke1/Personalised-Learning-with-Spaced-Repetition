#!/usr/bin/env python
"""
Run SM-2 and HLR baseline schedulers through the evaluation harness and
print a side-by-side results table.

Usage (from backend/ with venv active):
    python scripts/run_baselines.py

Optional flags:
    --warmup-frac F    warmup fraction per student (default 0.8)
    --no-hlr           skip HLR (faster, no scipy optimisation)
    --results-dir DIR  where to save results JSON (default results/)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

import numpy as np
import pandas as pd

from src.baselines.hlr import HLRScheduler
from src.baselines.sm2 import SM2Scheduler
from src.evaluation.harness import EvalResult, EvaluationHarness
from src.memory.memory_model import MemoryModel


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SRS baselines")
    p.add_argument("--warmup-frac",  type=float, default=0.8)
    p.add_argument("--no-hlr",       action="store_true")
    p.add_argument("--results-dir",  type=Path,  default=_BACKEND / "results")
    return p.parse_args()


def _train_test_split(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split by student (deterministic, first 80% of students by ID sort)."""
    students = np.sort(df["student_id"].unique())
    n_train  = max(1, int(len(students) * train_frac))
    train_students = set(students[:n_train])
    mask           = df["student_id"].isin(train_students)
    return df[mask].copy(), df[~mask].copy()


def _print_table(results: list[EvalResult]) -> None:
    col_w = 26
    headers = ["Metric", *[r.scheduler_name for r in results]]
    rows = [
        ("AUC-ROC",                 [f"{r.auc_roc:.4f}"         for r in results]),
        ("MAE",                     [f"{r.mae:.4f}"              for r in results]),
        ("Forgetting rate (R<0.5)", [f"{r.forgetting_rate:.4f}"  for r in results]),
        ("Avg R at review",         [f"{r.avg_r_at_review:.4f}"  for r in results]),
        ("Cognitive load align.",   ["N/A"                        for _ in results]),
        ("Test interactions",       [f"{r.n_test_interactions:,}" for r in results]),
        ("Students evaluated",      [f"{r.n_students:,}"         for r in results]),
    ]

    sep   = "─" * (col_w * (1 + len(results)))
    hline = "+".join(["─" * col_w] * (1 + len(results)))
    header_line = "│".join([f"{h:<{col_w}}" for h in headers])

    print(f"\n{'═' * (col_w * (1 + len(results)))}")
    print("  Baseline Evaluation Results")
    print(f"{'═' * (col_w * (1 + len(results)))}")
    print(f"  {header_line}")
    print(f"  {'─' * (col_w * (1 + len(results)))}")
    for name, vals in rows:
        line = "│".join([f"{name:<{col_w}}", *[f"{v:<{col_w}}" for v in vals]])
        print(f"  {line}")
    print(f"{'═' * (col_w * (1 + len(results)))}\n")


def main() -> None:
    args = _parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    data_path = _BACKEND / "data" / "processed" / "assistments_interactions.csv"
    logging.getLogger().info("Loading interactions from %s", data_path)
    df = pd.read_csv(data_path)

    # ── Concept stats (for SM-2 RT mapping) ─────────────────────────────────
    logging.getLogger().info("Building concept stats …")
    model_stats = MemoryModel.from_interactions(df, fit_history=False)
    concept_stats = model_stats._stats  # {label: ConceptStats}

    # ── Train / test split ────────────────────────────────────────────────────
    train_df, test_df = _train_test_split(df, train_frac=0.8)
    logging.getLogger().info(
        "Split: %d train students, %d test students",
        train_df["student_id"].nunique(),
        test_df["student_id"].nunique(),
    )

    all_results: list[EvalResult] = []

    # ── SM-2 ──────────────────────────────────────────────────────────────────
    logging.getLogger().info("Running SM-2 …")
    sm2 = SM2Scheduler.from_concept_stats(concept_stats)
    sm2_result = EvaluationHarness(sm2, scheduler_name="SM-2").evaluate(
        df, warmup_frac=args.warmup_frac
    )
    all_results.append(sm2_result)

    # ── HLR ───────────────────────────────────────────────────────────────────
    if not args.no_hlr:
        logging.getLogger().info("Fitting HLR on %d train interactions …", len(train_df))
        hlr = HLRScheduler.fit(train_df, min_delta_days=1.0 / 1440)
        logging.getLogger().info("Running HLR …")
        hlr_result = EvaluationHarness(hlr, scheduler_name="HLR").evaluate(
            df, warmup_frac=args.warmup_frac
        )
        all_results.append(hlr_result)

    # ── Print table ───────────────────────────────────────────────────────────
    _print_table(all_results)

    # ── Save results JSON ────────────────────────────────────────────────────
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / "baseline_results.json"
    payload = []
    for r in all_results:
        payload.append({
            "scheduler":               r.scheduler_name,
            "n_students":              r.n_students,
            "n_test_interactions":     r.n_test_interactions,
            "auc_roc":                 r.auc_roc if not (r.auc_roc != r.auc_roc) else None,
            "mae":                     r.mae,
            "forgetting_rate":         r.forgetting_rate,
            "avg_r_at_review":         r.avg_r_at_review,
            "cognitive_load_alignment": None,
        })
    out_path.write_text(json.dumps(payload, indent=2))
    logging.getLogger().info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
