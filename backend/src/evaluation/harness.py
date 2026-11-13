"""
Evaluation harness for SRS schedulers.

Protocol
--------
For each student independently:
  1. Split interactions 80 % warmup / 20 % test (chronological).
  2. Replay warmup interactions through the scheduler (state update only).
  3. For each test interaction:
       a. Record the scheduler's predicted R at that timestamp.
       b. Feed the actual outcome back (state update).
  4. Collect (R_pred, actual_correct) pairs.

Metrics (computed across all test pairs)
-----------------------------------------
  auc_roc          sklearn roc_auc_score(actual, R_pred)
  mae              mean(|R_pred − actual|)
  forgetting_rate  mean(R_pred < forgetting_threshold)   default 0.5
  avg_r_at_review  mean(R_pred)                          review timing quality

  cognitive_load_alignment  NaN — placeholder for future wiring

The harness is scheduler-agnostic: any object with .update() and
.retrievability() matching the SM2 / HLR signatures works.

Public API
----------
    result = EvaluationHarness(scheduler).evaluate(df, warmup_frac=0.8)
    print(result)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Scheduler protocol
# ─────────────────────────────────────────────────────────────────────────────

@runtime_checkable
class SchedulerProtocol(Protocol):
    def update(
        self,
        student_id:    int,
        concept_label: str,
        correct:       int,
        rt_ms:         float,
        timestamp,
    ): ...

    def retrievability(
        self,
        student_id:    int,
        concept_label: str,
        at_time,
    ) -> float: ...


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    scheduler_name:          str
    n_students:              int
    n_test_interactions:     int
    auc_roc:                 float
    mae:                     float
    forgetting_rate:         float
    avg_r_at_review:         float
    cognitive_load_alignment: float   # NaN placeholder

    # ── ablation seam ────────────────────────────────────────────────────────
    # Held-out prediction arrays and the extended metric registry.  Optional and
    # defaulted so existing callers that build EvalResult positionally are
    # unaffected; see ablations/metrics.py.
    y_true:  np.ndarray | None = None
    r_pred:  np.ndarray | None = None
    metrics: dict | None = None

    def __str__(self) -> str:
        lines = [
            f"  Scheduler               : {self.scheduler_name}",
            f"  Students evaluated      : {self.n_students}",
            f"  Test interactions       : {self.n_test_interactions}",
            f"  AUC-ROC                 : {self.auc_roc:.4f}",
            f"  MAE                     : {self.mae:.4f}",
            f"  Forgetting rate (R<0.5) : {self.forgetting_rate:.4f}",
            f"  Avg R at review         : {self.avg_r_at_review:.4f}",
            f"  Cognitive load align.   : {'N/A (placeholder)'}",
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Harness
# ─────────────────────────────────────────────────────────────────────────────

class EvaluationHarness:
    """Replay-based evaluation harness.

    Parameters
    ----------
    scheduler : SchedulerProtocol
        Must implement .update() and .retrievability().
    scheduler_name : str
        Display name for the results table.
    forgetting_threshold : float
        R below which an observation is counted as a 'forgotten' review.
    """

    def __init__(
        self,
        scheduler:             SchedulerProtocol,
        scheduler_name:        str   = "scheduler",
        forgetting_threshold:  float = 0.5,
    ) -> None:
        self.scheduler            = scheduler
        self.scheduler_name       = scheduler_name
        self.forgetting_threshold = forgetting_threshold

    def evaluate(
        self,
        df:           pd.DataFrame,
        warmup_frac:  float = 0.8,
        min_test_n:   int   = 1,
        output_path:  Path | None = None,
        metric_registry: bool = False,
    ) -> EvalResult:
        """Run the evaluation.

        Parameters
        ----------
        df : DataFrame with columns
            student_id, concept_label, timestamp, correct, response_time_ms
        warmup_frac : float
            Fraction of each student's interactions used for warmup.
        min_test_n : int
            Students with fewer than this many test interactions are skipped.
        metric_registry : bool
            If True, also compute log-loss, Brier, ECE (two binning schemes) and
            the calibration slope from the same held-out arrays, and attach them
            as `result.metrics`.  The arrays themselves are always attached as
            `result.y_true` / `result.r_pred`.

        Returns
        -------
        EvalResult
        """
        df = df.copy()
        df["ts_utc"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values(["student_id", "ts_utc"]).reset_index(drop=True)

        all_R:           list[float] = []
        all_correct:     list[int]   = []
        all_student_ids: list[int]   = []
        n_students_evaluated         = 0

        for student_id, sdf in df.groupby("student_id", sort=False):
            sdf = sdf.sort_values("ts_utc").reset_index(drop=True)
            n   = len(sdf)
            warmup_end = max(1, math.floor(n * warmup_frac))

            warmup = sdf.iloc[:warmup_end]
            test   = sdf.iloc[warmup_end:]

            if len(test) < min_test_n:
                continue

            # ── Warmup replay ────────────────────────────────────────────────
            for row in warmup.itertuples(index=False):
                self.scheduler.update(
                    student_id    = int(row.student_id),
                    concept_label = str(row.concept_label),
                    correct       = int(row.correct),
                    rt_ms         = float(row.response_time_ms),
                    timestamp     = row.ts_utc,
                )

            # ── Test replay ──────────────────────────────────────────────────
            for row in test.itertuples(index=False):
                R_pred = self.scheduler.retrievability(
                    student_id    = int(row.student_id),
                    concept_label = str(row.concept_label),
                    at_time       = row.ts_utc,
                )
                all_R.append(float(R_pred))
                all_correct.append(int(row.correct))
                all_student_ids.append(int(student_id))

                self.scheduler.update(
                    student_id    = int(row.student_id),
                    concept_label = str(row.concept_label),
                    correct       = int(row.correct),
                    rt_ms         = float(row.response_time_ms),
                    timestamp     = row.ts_utc,
                )

            n_students_evaluated += 1

        R_arr = np.array(all_R,       dtype=float)
        y_arr = np.array(all_correct, dtype=int)

        n_pairs = len(R_arr)
        if n_pairs == 0:
            raise RuntimeError("No test pairs collected; check warmup_frac or data.")

        # AUC-ROC — needs both classes present
        if len(np.unique(y_arr)) < 2:
            auc = float("nan")
            logger.warning("Only one class in test labels; AUC-ROC is undefined.")
        else:
            auc = float(roc_auc_score(y_arr, R_arr))

        mae              = float(np.mean(np.abs(R_arr - y_arr)))
        forgetting_rate  = float(np.mean(R_arr < self.forgetting_threshold))
        avg_r_at_review  = float(np.mean(R_arr))

        logger.info(
            "[%s] evaluated %d students, %d test pairs",
            self.scheduler_name, n_students_evaluated, n_pairs,
        )

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "student_id": all_student_ids,
                "R_pred":     all_R,
                "correct":    all_correct,
            }).to_csv(output_path, index=False)
            logger.info("[%s] saved per-interaction data → %s", self.scheduler_name, output_path)

        metrics = None
        if metric_registry:
            from ablations.metrics import compute_all
            metrics = compute_all(y_arr, R_arr)

        return EvalResult(
            scheduler_name          = self.scheduler_name,
            n_students              = n_students_evaluated,
            n_test_interactions     = n_pairs,
            auc_roc                 = auc,
            mae                     = mae,
            forgetting_rate         = forgetting_rate,
            avg_r_at_review         = avg_r_at_review,
            cognitive_load_alignment= float("nan"),
            y_true                  = y_arr,
            r_pred                  = R_arr,
            metrics                 = metrics,
        )
