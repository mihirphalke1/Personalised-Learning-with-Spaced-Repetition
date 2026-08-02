#!/usr/bin/env python
"""
Train and evaluate the three deep / retrieval-augmented baselines:
  DKVMN  — Dynamic Key-Value Memory Network (pykt-toolkit)
  DKT    — Deep Knowledge Tracing LSTM (DRL-SRS knowledge state)
  KARL   — retrieval-augmented scheduling (sentence-transformers)

Results are merged with the prior SM-2 / HLR / MemModel numbers and
printed in a single comparison table, then saved to
  results/deep_baseline_results.json

Usage (from backend/ with venv active):
    python scripts/run_deep_baselines.py
    python scripts/run_deep_baselines.py --epochs 10   # faster smoke-test
    python scripts/run_deep_baselines.py --cpu          # force CPU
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
import torch

from src.baselines.dkt import DKTScheduler, train_dkt
from src.baselines.dkvmn import DKVMNScheduler, train_dkvmn
from src.baselines.karl import KARLScheduler
from src.evaluation.harness import EvalResult, EvaluationHarness
from src.memory.memory_model import MemoryModel


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run deep SRS baselines")
    p.add_argument("--epochs",      type=int,   default=20,
                   help="Training epochs for DKVMN and DKT (default 20)")
    p.add_argument("--warmup-frac", type=float, default=0.8)
    p.add_argument("--cpu",         action="store_true",
                   help="Force CPU even if MPS is available")
    p.add_argument("--skip-dkvmn",  action="store_true")
    p.add_argument("--skip-dkt",    action="store_true")
    p.add_argument("--skip-karl",   action="store_true")
    p.add_argument("--results-dir", type=Path, default=_BACKEND / "results")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _train_test_split(
    df: pd.DataFrame, train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split by student (deterministic, first 80 % of sorted student IDs)."""
    students   = np.sort(df["student_id"].unique())
    n_train    = max(1, int(len(students) * train_frac))
    train_ids  = set(students[:n_train])
    mask       = df["student_id"].isin(train_ids)
    return df[mask].copy(), df[~mask].copy()


def _pick_device(force_cpu: bool) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _print_table(results: list[EvalResult]) -> None:
    col_w   = 28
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

    total_w = col_w * (1 + len(results))
    print(f"\n{'═' * total_w}")
    print("  Baseline Evaluation Results (all schedulers)")
    print(f"{'═' * total_w}")
    header_line = "│".join([f"{h:<{col_w}}" for h in headers])
    print(f"  {header_line}")
    print(f"  {'─' * total_w}")
    for name, vals in rows:
        line = "│".join([f"{name:<{col_w}}", *[f"{v:<{col_w}}" for v in vals]])
        print(f"  {line}")
    print(f"{'═' * total_w}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger()

    device = _pick_device(args.cpu)
    log.info("Device: %s", device)

    # ── Load data ─────────────────────────────────────────────────────────────
    data_path = _BACKEND / "data" / "processed" / "assistments_interactions.csv"
    log.info("Loading interactions from %s", data_path)
    df = pd.read_csv(data_path)

    # ── Build label → index mapping (deterministic, 101 labels) ──────────────
    all_labels    = sorted(df["concept_label"].unique())
    label_to_idx  = {lbl: i for i, lbl in enumerate(all_labels)}
    n_concepts    = len(all_labels)
    log.info("Concept labels: %d", n_concepts)

    # ── Train / test split ────────────────────────────────────────────────────
    train_df, test_df = _train_test_split(df, train_frac=0.8)
    log.info(
        "Split: %d train students / %d test students",
        train_df["student_id"].nunique(),
        test_df["student_id"].nunique(),
    )

    all_results: list[EvalResult] = []

    # ─────────────────────────────────────────────────────────────────────────
    # DKVMN
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_dkvmn:
        # DKVMN training is batch-mode; MPS support via pykt can be inconsistent.
        # Fall back to CPU if training on MPS raises an error.
        dkvmn_device = device
        try:
            log.info("Training DKVMN (%d epochs) on %s …", args.epochs, dkvmn_device)
            dkvmn_model = train_dkvmn(
                train_df,
                label_to_idx,
                n_concepts  = n_concepts,
                n_epochs    = args.epochs,
                device      = dkvmn_device,
            )
        except Exception as exc:
            log.warning("DKVMN training on %s failed (%s); retrying on CPU.", dkvmn_device, exc)
            dkvmn_device = torch.device("cpu")
            dkvmn_model  = train_dkvmn(
                train_df,
                label_to_idx,
                n_concepts = n_concepts,
                n_epochs   = args.epochs,
                device     = dkvmn_device,
            )

        # Use CPU for inference: MPS per-call overhead dominates 250k sequential ops
        dkvmn_sched = DKVMNScheduler(dkvmn_model, label_to_idx, device=torch.device("cpu"))
        log.info("Evaluating DKVMN …")
        dkvmn_result = EvaluationHarness(dkvmn_sched, scheduler_name="DKVMN").evaluate(
            df, warmup_frac=args.warmup_frac
        )
        all_results.append(dkvmn_result)
        log.info("DKVMN  AUC=%.4f  MAE=%.4f", dkvmn_result.auc_roc, dkvmn_result.mae)

    # ─────────────────────────────────────────────────────────────────────────
    # DKT / DRL-SRS
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_dkt:
        log.info("Training DKT/DRL-SRS (%d epochs) on %s …", args.epochs, device)
        dkt_model = train_dkt(
            train_df,
            label_to_idx,
            n_concepts = n_concepts,
            n_epochs   = args.epochs,
            device     = device,
        )
        dkt_sched = DKTScheduler(dkt_model, label_to_idx, device=torch.device("cpu"))
        log.info("Evaluating DKT/DRL-SRS …")
        dkt_result = EvaluationHarness(dkt_sched, scheduler_name="DKT/DRL-SRS").evaluate(
            df, warmup_frac=args.warmup_frac
        )
        all_results.append(dkt_result)
        log.info("DKT    AUC=%.4f  MAE=%.4f", dkt_result.auc_roc, dkt_result.mae)

    # ─────────────────────────────────────────────────────────────────────────
    # KARL
    # ─────────────────────────────────────────────────────────────────────────
    if not args.skip_karl:
        log.info("Building KARL scheduler (encoding %d concept labels) …", n_concepts)
        karl_sched = KARLScheduler.build(df)
        log.info("Evaluating KARL …")
        karl_result = EvaluationHarness(karl_sched, scheduler_name="KARL").evaluate(
            df, warmup_frac=args.warmup_frac
        )
        all_results.append(karl_result)
        log.info("KARL   AUC=%.4f  MAE=%.4f", karl_result.auc_roc, karl_result.mae)

    # ─────────────────────────────────────────────────────────────────────────
    # Merge with prior results (SM-2, HLR, MemModel) if present
    # ─────────────────────────────────────────────────────────────────────────
    prior_json = args.results_dir / "baseline_results.json"
    rl_json    = args.results_dir / "rl_comparison.json"
    prior_results: list[EvalResult] = []

    if prior_json.exists():
        for entry in json.loads(prior_json.read_text()):
            prior_results.append(EvalResult(
                scheduler_name          = entry["scheduler"],
                n_students              = entry["n_students"],
                n_test_interactions     = entry["n_test_interactions"],
                auc_roc                 = entry["auc_roc"] or float("nan"),
                mae                     = entry["mae"],
                forgetting_rate         = entry["forgetting_rate"],
                avg_r_at_review         = entry["avg_r_at_review"],
                cognitive_load_alignment= float("nan"),
            ))

    # Add MemModel + RL-PPO from rl_comparison.json if it exists
    rl_extra_names = {"MemoryModel", "MemModel", "RL-PPO"}
    if rl_json.exists():
        for entry in json.loads(rl_json.read_text()).get("harness", []):
            name = entry.get("scheduler_name", entry.get("scheduler", ""))
            if name in rl_extra_names:
                prior_results.append(EvalResult(
                    scheduler_name          = name,
                    n_students              = entry["n_students"],
                    n_test_interactions     = entry["n_test_interactions"],
                    auc_roc                 = entry["auc_roc"] or float("nan"),
                    mae                     = entry["mae"],
                    forgetting_rate         = entry["forgetting_rate"],
                    avg_r_at_review         = entry["avg_r_at_review"],
                    cognitive_load_alignment= float("nan"),
                ))

    combined = prior_results + all_results

    # ── Print table ───────────────────────────────────────────────────────────
    if combined:
        _print_table(combined)
    else:
        log.warning("No results to display (all skipped?).")

    # ── Save ──────────────────────────────────────────────────────────────────
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / "deep_baseline_results.json"
    payload = [
        {
            "scheduler":               r.scheduler_name,
            "n_students":              r.n_students,
            "n_test_interactions":     r.n_test_interactions,
            "auc_roc":                 None if r.auc_roc != r.auc_roc else r.auc_roc,
            "mae":                     r.mae,
            "forgetting_rate":         r.forgetting_rate,
            "avg_r_at_review":         r.avg_r_at_review,
            "cognitive_load_alignment": None,
        }
        for r in all_results
    ]
    out_path.write_text(json.dumps(payload, indent=2))
    log.info("Deep baseline results saved to %s", out_path)


if __name__ == "__main__":
    main()
