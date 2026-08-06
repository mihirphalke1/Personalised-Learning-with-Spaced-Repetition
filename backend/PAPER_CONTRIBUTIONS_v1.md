# Real-Data Evidence, the Identifiability Limit, and Two Adoptable Contributions

*Draft v1 for Step 4 — addresses reviewer observations 2 (simulator reliance) and
5 (contribution). Two moves: (a) foreground the simulator-free evidence and reframe
the simulator reliance as a consequence of a theorem, not a shortcut; (b) promote
the two reusable artifacts already latent in the work — a de-confounded metric and
a scheduler-centric evaluation protocol — to named, formally stated contributions.
Numbers cite our own artifacts (Part B of `CLAIMS_AND_SOURCES.md`); the theorems
are §4.5 of `PAPER_THEORY_v1.md`.*

---

## 5.1 What the real data already establishes (foreground this)

The manuscript's simulator-free evidence is currently scattered; collected, it is
substantial and carries the *direction* of every claim without any simulator.

| Evidence (100% real logs) | Result | Source |
|---|---|---|
| who/what/when decomposition, 4 datasets | difficulty+ability dominate; forgetting coef small and grows −0.02→−0.05→−0.37 | §3.2, `mechanism_crossdataset_v6.csv` |
| EdNet (11.8M interactions, 4th domain) | who/what dominance replicates; temporal add ΔAUC +0.002 | §3.2 |
| forgetting-vs-prior gradient | tie (ASSISTments) → prior wins (Duolingo) → forgetting wins (Anki) | §3.3, `{memory,duolingo,anki}_fit_eval_v6.csv` |
| 298k Anki reviews, FWL de-confounding | raw recall-vs-interval flat (0.872→0.841) is selection bias; residual slope −0.085 | §3.4, `anki_ope_v6.csv` |
| **DifficultyPrior** (strong, time-blind predictor) | AUC **0.645** (2nd-best) → scheduling competence **0.000** | §3.4, `anki_ope_v6.csv` |
| shortcut ablation (Step 2, leg 1) | removing who/what craters prediction (−0.09…−0.26); removing forgetting ≈0 | `shortcut_ablation_v6.csv` |

The single most quotable simulator-free fact: **a strong, calibrated recall
predictor can have exactly zero scheduling value, on 100% real outcomes.** The
paper should lead the empirical story with this, not with simulation.

## 5.2 The simulator reliance, reframed as a theorem (not an apology)

Reviewers ask whether the scheduling conclusion generalizes beyond simulators. The
honest and stronger answer separates two questions:

- **Direction** — "do better predictors schedule worse?" — is confirmed on real
  logs (§5.1). No simulator is needed for the sign of the effect.
- **Magnitude** — "by how much, for scheduler X vs Y?" — *cannot* be read off real
  logs, and this is a theorem, not a limitation of our data.

By the identifiability result (Prop 4, §4.5), under a competent, near-deterministic
logging policy (`t = π(card state)`, i.e. FSRS/SM-2 "show when due") the causal
forgetting slope is **not point-identified**: the chosen interval is a deterministic
function of card state, so no residual interval variation remains to estimate the
slope from. More logs do not help — the deficiency is structural. Recovering
magnitude therefore requires either (i) interventional interval variation
(randomized scheduling, rarely available) or (ii) a simulator with a *known*
generative slope. Our independent-simulator panel is option (ii), chosen precisely
because option (i) is unavailable at scale.

This converts the reviewer's objection into a contribution: we do not lean on
simulators for want of real data; we prove that the magnitude question is
observationally under-identified, and we build the minimal, de-circularized
simulation needed to answer it. The gradient in §3.3 is the same theorem seen from
the other side — forgetting becomes estimable exactly where a scheduler injected
interval variation (Anki), and not where it did not (Duolingo, massed practice).

## 5.3 Contribution A — **Scheduling Competence (SC)**: a de-confounded metric

**Problem it solves.** Prediction AUC does not measure scheduling utility (this
paper), yet real logs cannot be read naively because interval and outcome are
confounded by the logging policy. SC is a single scalar, computable on real logs,
that isolates the interval/forgetting signal a scheduler can act on.

**Definition.** For a recall estimator producing `R̂` (a method's predicted recall
at the logged interval), and history-only, method-agnostic card-state features
`X_state` (review index, past recall rate, past mean rating, cumulative prior
lapses, log previous interval):

```
  SC(R̂)  =  AUC( y ~ X_state + R̂ )  −  AUC( y ~ X_state )
```

the held-out AUC *lift* the estimate adds beyond what card history alone explains.
A validity check accompanies it (Frisch–Waugh–Lovell): residualize outcome and
`log Δt` on `X_state`; `corr(interval_resid, outcome_resid)` must turn negative —
the forgetting curve the raw marginal hid.

**Key properties.**
1. *Time-blindness → 0.* A predictor whose `R̂` is a function of card state alone
   (no interval response) has `SC = 0` by construction. This is not a bug: it is the
   defining behavior. Our DifficultyPrior (AUC 0.645) realizes it — `SC = 0.000` —
   an in-panel validation of the metric.
2. *Separates the axes.* SC and prediction AUC are computed on the same held-out
   reviews but need not agree; their divergence is exactly the paper's thesis.
3. *Bounded magnitude, honest by design.* By Prop 4, a competent scheduler flattens
   the very signal SC measures in its own logs, so SC's *magnitude* is
   conservative; SC certifies *direction and sign* on real data, and its small
   values are a feature (they quantify the identifiability limit), not weak evidence.

**How others use it.** Any SRS/KT paper proposing a scheduler can report `SC` on a
real revlog alongside prediction AUC; a method claiming scheduling value must show
`SC > 0` beyond card state, not merely high AUC. SC is dataset-portable (needs only
timestamped repeated-review logs) and method-agnostic (wraps any `R̂`).

**SC's own limitation (state it plainly).** SC inherits the identifiability limit of
Prop 4. On logs produced by a competent, near-deterministic scheduler the interval
signal is flattened, so SC is *small and has low statistical power precisely where
scheduling is already good* — the regime one most wants to certify. SC is therefore a
**conservative, direction-not-magnitude diagnostic**: a *floor* on scheduling value,
not a full measurement. It is most discriminating on logs with some interval
exploration or partial scheduling (e.g. mixed-policy or early-stage deployments), and
least informative on maturely-scheduled logs. Reporting it should always be paired
with the identifiability caveat, not read as a scheduling benchmark.

## 5.4 Secondary contribution — the **Scheduler-Centric Evaluation Protocol (SCEP)**

*Billed as a secondary, practical output, not a co-equal contribution: it packages
existing controls into a checklist rather than introducing a new technique.* Any
prediction-driven-scheduling claim should clear it. Four components:

1. **Dual-axis reporting.** Report prediction (held-out recall AUC, leakage-safe
   past-only features, per-learner chronological split) and scheduling (retention/
   competence) as *separate* numbers. Never report prediction AUC as evidence of
   scheduling utility.
2. **Independent-simulator panel (ISP).** Evaluate scheduling under ≥2 memory
   families whose generative process differs from every scheduler's own belief
   (we use continuous S/D, BKT, and ACT-R). "A different family agrees" is far
   stronger than "different seeds of the scheduler's own model," which grades its
   own homework — the failure mode that inflated our own earlier GMT-SRS result.
3. **Circularity & policy controls.** Include the fair-policy control (give every
   predictor the same spacing mechanism, so results are not an artifact of a naive
   argmin-probability rule) and the time-aware control (a time-sensitive KT model,
   to isolate time-blindness). In our panel both survive: ρ = −0.73 fair-policy;
   time-awareness does not rescue scheduling.
4. **Real-log direction check + stated identifiability limit.** Confirm the *sign*
   on real logs with SC (§5.3), and report explicitly that magnitude is
   under-identified (Prop 4), so simulation carries magnitude and real data carries
   direction.

SCEP is the concrete, adoptable output for the community: a way to evaluate
prediction-driven schedulers that cannot be gamed by a better AUC number and cannot
fool itself with a home-field simulator.

## 5.5 How this closes reviewer observations 2 and 5

- **Observation 2 (simulator reliance).** Answered two ways: the *direction* is
  established on real logs (§5.1, foregrounded), and the *magnitude*'s reliance on
  simulation is justified by an identifiability theorem (§5.2), not conceded as a
  weakness.
- **Observation 5 (contribution).** The paper delivers two primary contribution
  types the reviewer invited, a **theoretical insight** (§4, `PAPER_THEORY_v1.md`,
  including the exact non-identifiability Prop 4) and a **metric** (SC, §5.3), plus a
  **secondary evaluation protocol** (SCEP, §5.4). This elevates the work from "we
  observed an anti-correlation" to "here is why it holds, the metric to detect it,
  and a checklist to evaluate around it," framed as an instance of the
  predict-then-optimize gap newly demonstrated in spaced repetition.
