"""
Spacing-aware selection policy wrapper (fairness control for deep predictors).

The evaluation simulation drives any scheduler without a native `select()` by the
argmin-R fallback: review the seen concept with the lowest current retrievability
(for a KT model, R̂ = P(correct), so this reviews the most-likely-failure).  That
raw policy has **no spacing**, whereas the proposed GMT-SRS scheduler does — so a
skeptic can attribute part of GMT's scheduling win to the spacing mechanism rather
than to anything wrong with the deep predictors.

This wrapper removes that confound.  It gives *any* base scheduler GMT-SRS's
**exact** spacing factor, layered over the base's own recall estimate:

    priority(c) = (1 − R̂_base(c)) · spacing_factor(days_since_last_review(c))
    spacing_factor(d) = clip(p_min + (1 − p_min)·d/K,  p_min, 1)   for 0 ≤ d < K
                      = 1                                           otherwise
    select ← argmax_c priority(c)

With spacing_factor identical to GMT (K=3, p_min=0.3), the only remaining
difference between a wrapped deep predictor and GMT-SRS is GMT's transfer term and
the quality of the recall estimate itself — the spacing advantage is neutralised.

The wrapper delegates update()/retrievability() to the base scheduler unchanged and
tracks its own per-(student, concept) last-review time for the spacing factor.
"""

from __future__ import annotations

from datetime import datetime, timezone

from src.memory.memory_model import _parse_timestamp


class SpacingPolicyScheduler:
    def __init__(self, base, spacing_k: int = 3, spacing_penalty: float = 0.3):
        self.base = base
        self.spacing_k = spacing_k
        self.spacing_penalty = spacing_penalty
        self._last: dict[tuple[int, str], datetime] = {}

    # ── delegate state to the base scheduler ────────────────────────────────
    def update(self, student_id, concept_label, correct, rt_ms, timestamp):
        self.base.update(student_id, concept_label, correct, rt_ms, timestamp)
        self._last[(student_id, concept_label)] = _parse_timestamp(timestamp)

    def retrievability(self, student_id, concept_label, at_time):
        return self.base.retrievability(student_id, concept_label, at_time)

    # ── spacing-aware selection (the fair policy) ───────────────────────────
    def _spacing_factor(self, student_id, concept_label, at_time) -> float:
        last = self._last.get((student_id, concept_label))
        if last is None or self.spacing_k <= 0:
            return 1.0
        days = (at_time - last).total_seconds() / 86_400.0
        if 0.0 <= days < self.spacing_k:
            return self.spacing_penalty + (1.0 - self.spacing_penalty) * (days / self.spacing_k)
        return 1.0

    def select(self, student_id, seen_labels, at_time):
        at_time = _parse_timestamp(at_time)
        best, best_val, utils = None, -1.0, {}
        for c in seen_labels:
            need = 1.0 - self.base.retrievability(student_id, c, at_time)
            val = need * self._spacing_factor(student_id, c, at_time)
            utils[c] = val
            if val > best_val:
                best, best_val = c, val
        return best, utils
