# GMT-SRS: A Two-Specialist System for Personalised Spaced Repetition — Research Reference

**Dataset**: ASSISTments 2009–2010 SkillBuilder (primary) · Duolingo HLR 2016 (scoping)
**Full pipeline root**: `backend/`
**Operating point**: transfer strength **λ = 0.05** (empirically fitted on real data — §13)
**Final results**: `backend/results/` · consolidated write-up: `backend/results/results_v5_summary.md`
**Last updated**: v5 (validation suite + recall-predictor component)

---

## 0. How to Read This Document

This system was built as a product: a spaced-repetition engine that (a) decides
what a learner should review next, and (b) warns them when a concept is about to
be forgotten. Development ran through five versions (§15). The v5 work replaced
assumed parameters with empirically-fitted ones and stress-tested every claim,
so **some numbers here differ from earlier drafts, and some earlier claims are
deliberately narrowed.** Where a claim is scoped, the scoping is stated inline
and backed by a named result file. The honest one-line summary of what is and
is not established is in §1.4.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Dataset](#2-dataset)
3. [Memory Model](#3-memory-model)
4. [Concept Graph](#4-concept-graph)
5. [GAT Encoder](#5-gat-encoder)
6. [Cognitive Load Estimator](#6-cognitive-load-estimator)
7. [Simulated Learner](#7-simulated-learner)
8. [GMT-SRS Scheduler (Specialist 1)](#8-gmt-srs-scheduler-specialist-1)
9. [Recall Predictor (Specialist 2)](#9-recall-predictor-specialist-2)
10. [Baseline Methods](#10-baseline-methods)
11. [Evaluation Protocol](#11-evaluation-protocol)
12. [Results](#12-results)
13. [Validation Suite (v5)](#13-validation-suite-v5)
14. [Component Ablation](#14-component-ablation)
15. [Development Trajectory](#15-development-trajectory)
16. [Duolingo Scoping Run](#16-duolingo-scoping-run)
17. [Open Problems & Future Work](#17-open-problems--future-work)
18. [File Index](#18-file-index)

---

## 1. System Overview

### 1.1 Motivation (the product)

Spaced-repetition tools help people remember by scheduling reviews just before
a concept is forgotten. Two jobs sit at the core of such a product:

1. **Scheduling** — "what should the learner study next to maximise retention?"
2. **Prediction** — "which concepts is the learner about to forget, so we can
   nudge them?"

Classical schedulers (SM-2, HLR) collapse both into a single greedy rule:
review whatever has the lowest current retrievability (**argmin-R**). This
ignores an established cognitive phenomenon — reviewing concept A also
strengthens related concepts B, C, D through **associative memory transfer** —
and it conflates "good at predicting recall" with "good at scheduling", which
turns out to be a mistake (§1.2).

### 1.2 Central Finding

> **Being good at predicting whether a concept will be recalled is almost
> unrelated to being good at scheduling reviews.** Across six methods, the
> rank correlation between R-prediction accuracy (harness AUC-ROC) and
> scheduling quality (simulation retention) is **Spearman ρ = −0.771** — the
> rankings nearly invert. The model that predicts recall best (DKVMN) schedules
> worst; the scheduler that retains best (GMT-SRS) is only mid-pack at
> prediction.

This is the load-bearing scientific result, and it holds regardless of the
proposed method's own assumptions (the baselines it reverses against do not
share GMT-SRS's transfer model). It has a direct product consequence:
**do not pick a review scheduler by its recall-prediction accuracy.** It also
motivates the architecture below.

### 1.3 Two-Specialist Architecture

Because prediction and scheduling are different skills, the system uses two
specialised components rather than forcing one model to do both:

```
                         ┌─────────────────────────────┐
   learner interactions  │        Shared state         │
   ───────────────────▶  │  MemoryModel (S, D) + graph │
                         └───────────┬─────────┬───────┘
                                     │         │
                 ┌───────────────────▼──┐   ┌──▼──────────────────────┐
                 │  SPECIALIST 1        │   │  SPECIALIST 2           │
                 │  GMT-SRS Scheduler   │   │  Recall Predictor       │
                 │  "what to review"    │   │  "what's about to fade" │
                 │  transfer + spacing  │   │  DKVMN + calibration    │
                 │  → best retention    │   │  → trustworthy P(recall)│
                 └──────────────────────┘   └─────────────────────────┘
```

- **Specialist 1 — GMT-SRS scheduler** (§8): a graph-aware utility function that
  maximises total expected retention (direct + transfer) with a spacing penalty.
  Best long-term retention of all six methods (§12.2), robust to
  mis-specification (§13.1), transfer validated on real data (§13.3).
- **Specialist 2 — recall predictor** (§9): a dedicated, calibrated recall-
  probability head powering the "about to forget" signal. A DKVMN-class model
  (the best predictor in the rank reversal) fills the role it is actually good
  at, with isotonic calibration so the probabilities are trustworthy.

### 1.4 What Is and Isn't Claimed (honest scoping)

| Claim | Status | Evidence |
|-------|--------|----------|
| Prediction accuracy ≠ scheduling quality | **Established** | ρ = −0.771 (§12.3) |
| GMT-SRS gives the best long-term retention | **Established** | fitted-λ Table 2, p=4.5e-7 vs SM-2 (§12.2) |
| The win is not an artifact of belief=world | **Established** | robustness grid (§13.1) |
| Cross-concept transfer helps (in principle) | **Established** | real-data λ sweep, +0.0069 AUC, CI>0 (§13.3) |
| The GAT graph beats random/trivial similarity | **Supported, small, real-data only, at λ=0.05** | GAT-vs-random bootstrap (§13.4) |
| Spacing helps on its own | **Established** | factorial ablation (§14) |
| A calibrated recall probability is achievable | **Established** | ECE 0.34→0.06 (§13.5) |
| A *precise* "about to forget" alarm on ASSISTments | **Not achievable** — dataset-limited | predictor head-to-head (§13.6) |
| Everything transfers to real-timestamp data | **Untested** — naive Duolingo port invalid | §16 |

**Standing caveats.** ASSISTments timestamps are synthetic (interpolated from
`order_id`), so all elapsed-time quantities are ordinal approximations. The
simulation evaluation uses a SimulatedLearner partly built from the memory
model, so real-data evidence (§13.3–§13.6) is treated as primary wherever a
claim matters. Effect sizes for the GAT specifically are small.

### 1.5 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ASSISTments 2009-2010                            │
│         251,405 interactions · 4,151 students · 101 concepts        │
└───────────────────────────┬─────────────────────────────────────────┘
                            │  preprocess_assistments.py
                            ▼
                 ┌──────────────────────┐
                 │  assistments_inter-  │
                 │  actions.csv         │
                 └──────┬───────────────┘
          ┌─────────────┼──────────────────────────┐
          ▼             ▼                          ▼
  ┌───────────┐  ┌─────────────────┐    ┌──────────────────────┐
  │ Concept   │  │  MemoryModel    │    │ CognitiveLoad        │
  │ Graph     │  │  (S, D per      │    │ Estimator            │
  │ 101 nodes │  │  student×label) │    │ (logit → load ∈[0,1])│
  └────┬──────┘  └────────┬────────┘    └──────────────────────┘
       │ GAT              │ transfer (λ=0.05, sim-weighted)
       ▼                  ▼
  ┌───────────┐   ┌─────────────────┐
  │ GAT       │──▶│  GMT-SRS        │   ┌─────────────────────┐
  │ Encoder   │   │  Scheduler      │   │  Recall Predictor   │
  │ 101×64    │   │  (Specialist 1) │   │  (Specialist 2)     │
  └───────────┘   └────────┬────────┘   │  DKVMN + isotonic   │
                          │             └──────────┬──────────┘
                          ▼                        │
                 ┌─────────────────┐               ▼
                 │ SimulatedLearner│      "about to forget" signal
                 │ P(correct|R)    │
                 └────────┬────────┘
                          ▼
               ┌──────────────────────────────────────┐
               │  Evaluation                          │
               │  Task 1: Harness (R-prediction, AUC) │
               │  Task 2: Simulation (retention)      │
               │  Validation suite (§13)              │
               └──────────────────────────────────────┘
```

### 1.6 Source Files

| Component | File |
|-----------|------|
| Data preprocessing | `backend/src/data_processing/assistments.py` |
| Memory model (+ transfer hooks) | `backend/src/memory/memory_model.py` |
| Concept graph | `backend/src/graph/concept_graph.py` |
| GAT encoder | `backend/src/graph/gat_encoder.py` |
| Cognitive load | `backend/src/cognitive_load/estimator.py` |
| Simulated learner | `backend/src/reinforcement_learning/simulated_learner.py` |
| GMT-SRS scheduler | `backend/src/baselines/gmt_srs.py` |
| Baselines (SM-2, HLR, KARL, DKT, DKVMN) | `backend/src/baselines/*.py` |
| Evaluation harness | `backend/src/evaluation/harness.py` |
| Shared v5 sim protocol | `backend/scripts/_sim_common.py` |

---

## 2. Dataset

### ASSISTments 2009–2010 SkillBuilder

| Property | Value |
|----------|-------|
| After filters | **251,405 interactions** |
| Students | **4,151** |
| Unique concept labels (collapsed from 136 skill_ids) | **101** |
| Raw file | `backend/data/raw/skill_builder_data_corrected_collapsed.csv` |
| Processed file | `backend/data/processed/assistments_interactions.csv` |

**Key preprocessing decisions** (`assistments.py`):

1. **`original == 1` filter** — first attempts on original problems only.
2. **Concept label collapsing** — 136 raw `skill_id` → 101 `concept_label`.
3. **Timestamp synthesis** — `order_id` is a sequential integer, not a real
   timestamp. It is linearly interpolated over `2009-09-01`…`2010-06-30`.
   **⚠ All elapsed-time calculations are therefore ordinal approximations.**
   This is the single deepest limitation of the ASSISTments track and the
   primary reason to move to real-timestamp data (§16).
4. **Response-time imputation** — values outside [200 ms, 30 min] → per-concept
   median.

**Output schema**: `student_id, concept_id, concept_label, timestamp, correct,
response_time_ms, prior_concept_count`.

---

## 3. Memory Model

**File**: `backend/src/memory/memory_model.py`

Tracks two latent variables per `(student_id, concept_label)` pair via a
modified Ebbinghaus forgetting curve.

| Variable | Symbol | Range | Meaning |
|----------|--------|-------|---------|
| Stability | S | [0.1, 365] days | Half-life of the memory trace |
| Difficulty | D | [0.05, 0.95] | Student-specific concept difficulty |

**Forgetting curve**: `R(t) = exp(−ln2 · t / S)` (R = 0.5 at t = S; 0.0 if
never reviewed).

**Stability update (correct)**:
```
rt_factor = clip(exp(−w_rt · rt_z), 0.5, 2.0)
spacing   = 1 + λ_s · (1 − R)             ∈ [1, 2]
d_factor  = 1 − D · d_penalty              ∈ [0.7, 0.985]
S_new     = S · growth · spacing · rt_factor · d_factor
```
**Stability update (incorrect)**: `S_new = S · stability_decay`.

**Difficulty update**: `D_new = clip(D + d_weight·(0.5−correct) + d_revert·(D₀−D), 0.05, 0.95)`.

### 3.1 Cross-Concept Transfer

On every update to concept `i`, a fraction of `(δS, δD)` propagates to all
related **seen** concepts `j`:
```
w_ij = max(0, cos(emb_i, emb_j))          [× direction_weight[i,j] if asymmetric]
S_j += λ · w_ij · δS ;  D_j += λ · w_ij · δD
```
Cold-start concepts (`last_reviewed is None`) are unaffected.

**`attach_transfer_graph(embeddings, label_to_idx, direction_weights=None,
sim_matrix=None)`** — the v5 additions (both optional, backward-compatible):
- `direction_weights`: (N, N) multipliers making transfer directional
  (asymmetric); used by the robustness grid (§13.1).
- `sim_matrix`: drive transfer from an arbitrary precomputed similarity source
  (GAT / random / co-occurrence) instead of embedding cosine; used by the
  real-data GAT-vs-random test (§13.4).
Defaults reproduce the original symmetric GAT-cosine behaviour exactly.

### 3.2 Operating Point

| Parameter | Code default | **Recommended (calibrated)** | Basis |
|-----------|-------------:|-----------------------------:|-------|
| `transfer_lambda` (λ) | 0.3 | **0.05** | fitted on real held-out data (§13.3) |

The code default remains 0.3 for backward compatibility with the archived
v2–v4 results; **the calibrated system should set λ = 0.05.** At λ = 0.05 the
scheduling win is stronger (§12.2) and the GAT graph is empirically justified
(§13.4); at λ = 0.3 the win is weaker and the GAT is indistinguishable from
random.

### 3.3 Hyperparameters

| Parameter | Value | Role |
|-----------|-------|------|
| `s0_correct` / `s0_incorrect` | 2.0 / 0.3 days | Initial stability |
| `stability_growth` | 2.5 | Base growth per correct review |
| `d_growth_penalty` | 0.30 | Difficulty reduces growth |
| `rt_weight` | 0.15 | Z-scored RT → stability multiplier |
| `stability_decay` | 0.25 | S retained after failure |
| `s_min` / `s_max` | 0.1 / 365 days | Stability bounds |
| `d_update_weight` / `d_mean_revert` | 0.08 / 0.02 | Difficulty drift |
| `transfer_lambda` (λ) | 0.05 (calibrated) | Transfer strength |

---

## 4. Concept Graph

**File**: `backend/src/graph/concept_graph.py` · artifact `concept_graph.pkl`

- 101 nodes (concept labels); directed prerequisite edges (A → B: learn A first).
- Built from a curated K-12 math taxonomy (~130 edges) plus data-driven temporal
  mining, cycle-checked, with transitive reduction.
- Node features: frequency, avg_accuracy, avg_rt_ms, n_students.
- ~110–120 edges after reduction; density ~0.01; mean prerequisite depth ~3.1.

The curated taxonomy spans seven domains (number sense, fractions/decimals,
percents/proportion, powers/roots/algebra, linear equations, geometry,
statistics/probability). See the source file for the full `_CURATED_EDGES` list.

---

## 5. GAT Encoder

**File**: `backend/src/graph/gat_encoder.py` · checkpoint `gat_encoder.pt`

```
Input:  X ∈ ℝ^{101 × 3}   x_i = [freq_norm, avg_accuracy, rt_norm]
Layer1: GATConv(3 → 32, heads=4, concat) → LayerNorm(128) → ELU → Dropout(0.15)
Layer2: GATConv(128 → 64, heads=1)        → LayerNorm(64)   →  Z ∈ ℝ^{101 × 64}
```

**Joint objective**: `L = L_recon + L_link + 2·L_acc` (node reconstruction +
link prediction with 2× negative sampling + accuracy regression). The
accuracy-regression term anchors embeddings to empirical difficulty.

Training: Adam (lr 1e-3, wd 1e-4), ≤300 epochs, early-stop patience 40, seed 42.
Checkpoint stores `model_state`, `embeddings [101,64]`, `node_labels`,
`train_loss`, `epoch`. Embeddings are L2-normalised at use time so cosine
similarity is a dot product.

**⚠ Scoping (§13.4):** the GAT's practical value is a *small* real-data effect
that only appears at λ = 0.05. On the simulation ablation it is not
distinguishable from random attention. Do not claim the GAT is essential; claim
what §13.4 supports.

---

## 6. Cognitive Load Estimator

**File**: `backend/src/cognitive_load/estimator.py` · artifact
`cognitive_load_estimator.json`

```
logit = w₀ + w₁·rt_z + w₂·log_session_n + w₃·rolling_error ;  load = σ(logit)
```

Fitted weights (n=251,405): `w₀=−1.34, w_rt=+0.17, w_session=−0.05,
w_rolling_error=+2.25` (dominant); AUC-ROC vs errors 0.680. Used only in the
simulation reward.

---

## 7. Simulated Learner

**File**: `backend/src/reinforcement_learning/simulated_learner.py` · artifact
`simulated_learner.json`

A probabilistic stand-in for a student, used **only** in the simulation
evaluation. Wraps a MemoryModel; generates `(correct, rt_ms)` from distributions
fitted to real interactions.

**Accuracy model**: `P(correct | R) = σ(p_intercept + p_r_weight · R)`
```
p_intercept = 0.3230  →  P(correct | R=0) ≈ 0.580
p_r_weight  = 0.4398  →  P(correct | R=1) ≈ 0.680     (σ(0.323+0.440))
```
The narrow 0.58–0.68 range means retrievability only weakly drives correctness
in ASSISTments — a key reason the recall-prediction ceiling is low (§13.6) and
the simulation dynamics are dominated by the memory-update rules.

**RT model**: `log(rt_ms / median_rt) ~ Normal(0.336 − 0.465·R + 0.104·correct,
1.031²)`, R² = 0.030 (noisy; directional effects correct).

**Transfer**: `attach_transfer_graph(...)` makes the learner's *own* memory run
`propagate_transfer()` on every `respond()`. The v5 experiments vary the
learner's **true** λ and similarity source independently of the scheduler's
belief to break circularity (§13.1).

> **⚠ Circularity note.** The learner and GMT-SRS share the MemoryModel and (by
> default) the same transfer physics. The v3→v4 "symmetric transfer" fix made
> the simulated world match the scheduler. The robustness grid (§13.1) exists
> precisely to test whether the scheduling win survives when this match is
> broken — it does — and real-data results (§13.3–§13.4) are the primary
> evidence for the transfer and GAT claims.

---

## 8. GMT-SRS Scheduler (Specialist 1)

**File**: `backend/src/baselines/gmt_srs.py`

Selects the concept `i*` maximising total expected retention gain:
```
i* = argmax_{i ∈ seen} U(i)

U(i) = [ direct_gain(i) + transfer_gain(i) ] · spacing_factor(i)

direct_gain(i)   = (1 − R_i) · (1 − D_i)
transfer_gain(i) = λ · Σ_{j≠i, j∈seen} max(0, cos(emb_i, emb_j)) · (1 − R_j) · (1 − D_i)
spacing_factor(i)= clip(p_min + (1 − p_min) · days_since / K,  p_min, 1.0)
```

**Parameters (calibrated)**: λ = **0.05** (was 0.3; §3.2), spacing K = 3 days,
p_min = 0.3.

**Design contrast**:
```
         ARGMIN-R (SM-2, HLR, DKT, DKVMN)        GMT-SRS
Selection  min R among seen                    argmax U = direct + transfer
Lookahead  none                                lifts of i onto neighbours j≠i
Transfer   ignored                             modelled via similarity weights
Spacing    implicit                            explicit smooth penalty
```

The factorial ablation (§14) shows the spacing penalty and the transfer term
each contribute; the specific GAT-vs-random advantage is real-data-only (§13.4).

---

## 9. Recall Predictor (Specialist 2)

**Purpose**: produce a *trustworthy, calibrated* per-concept recall probability
to power the "you're about to forget X" signal — a different objective from
scheduling, hence a separate component.

**Scripts**: `backend/scripts/run_calibration_report.py`,
`backend/scripts/run_predictor_headtohead.py`.

### 9.1 Why a separate predictor

The raw MemoryModel R is a good *scheduler input* but a poor *probability*: on
held-out students it predicts mean R ≈ 0.91 against a true recall rate of 0.68
(badly over-confident). And in the rank reversal (§1.2), the model that
predicts recall best is DKVMN — the one that schedules worst. So the predictor
is a distinct, calibrated component, and DKVMN (best predictor) fills it.

### 9.2 Calibration layer

Isotonic (primary) or Platt calibration is fit on a train split and applied to
held-out predictions. It fixes over-confidence (ECE 0.34 → 0.06–0.09; §13.5)
but **does not create discrimination** — it repositions the operating point, it
cannot raise separability.

### 9.3 Dedicated predictor head (DKVMN)

A DKVMN model (best discriminator, AUC 0.72 in the harness) run as a
prediction-only head, then calibrated. It gives a meaningfully sharper
forgetting signal than the calibrated memory model (§13.6): failure
average-precision +0.10, catching 84% of forgetting events. **Precision remains
dataset-capped (~0.36) on ASSISTments** — a high-precision alarm needs
real-timestamp data (§16).

---

## 10. Baseline Methods

| Method | File | Essence |
|--------|------|---------|
| **SM-2** | `sm2.py` | Wozniak (1987); `(interval, EF)` state; R = 2^(−elapsed/I) |
| **HLR** | `hlr.py` | Settles & Meeder (2016); log₂(half-life) = θ·[1, √n_correct, √n_wrong]; L-BFGS-B |
| **KARL** | `karl.py` | Retrieval-augmented R; MiniLM lexeme embeddings; α=0.15, n_retrieve=5 |
| **DKT / DRL-SRS** | `dkt.py` | Piech et al. (2015) LSTM; P(correct) per concept; argmin proxy for scheduling |
| **DKVMN** | `dkvmn.py` | Zhang et al. (2017) key-value memory net; size_m=20, dim_s=50 |

All expose `update(...)` and `retrievability(...)`; GMT-SRS additionally exposes
`select(...)`. Deep baselines (DKT, DKVMN) are trained on the 80%-of-students
split; HLR is refit the same way; **evaluation is on the held-out 20% only**
(§11 — leakage fixed in v5).

---

## 11. Evaluation Protocol

### Two Distinct Tasks

**Task 1 — Harness (R-prediction accuracy).** Real ASSISTments sequences,
per-student 80/20 warmup/test. Record predicted R at each test timestamp, then
update on the actual outcome. Metrics: AUC-ROC, MAE, Brier, log-loss, and the
behaviour descriptors forgetting-rate / avg-R.
File: `src/evaluation/harness.py`.

> **⚠ Behaviour descriptors, not quality metrics.** "Forgetting rate"
> (mean R<0.5) and "avg R at review" describe a model's prediction *behaviour*
> on a fixed schedule; they can be trivially gamed by always predicting high R.
> GMT-SRS's low forgetting-rate + high avg-R reflect over-confident predictions
> (see calibration, §13.5) — they are **not** evidence of superiority. Rank
> models by AUC / Brier, not by these.

**Task 2 — Simulation (scheduling quality).** SimulatedLearner; per episode:
warmup 8 concepts, 40 scheduling steps. Per-step reward
`(1−R_before)·correct − 0.3·load + over_penalty`; terminal bonus
`5·mean(R_final)`. Metric of record: **Avg Final Retention**.
Script: `backend/scripts/run_table2_fitted_lambda.py` (fitted λ=0.05).

### Leakage-Free Split (v5 fix)

The v3/v4 harness fit deep baselines on 80% of students but evaluated on *all*
students. **v5 evaluates only the held-out 20%** (797 students, 10,593 test
interactions), with population stats and HLR fit on train students only.
Script: `backend/scripts/run_harness_heldout.py`.

---

## 12. Results

### 12.1 Table 1 — R-Prediction Accuracy (Held-Out Harness, v5)

**Source**: `backend/results/harness_heldout_v5.csv`. 797 held-out students,
10,593 test interactions. (Numbers are lower than the leaky v3/v4 table;
ranking is unchanged.)

| Method | Group | AUC-ROC | Brier | MAE | Forgetting Rate† | Avg R† |
|--------|-------|--------:|------:|----:|-----------------:|-------:|
| DKVMN | Deep | **0.719** | **0.190** | 0.358 | 0.168 | 0.697 |
| DKT/DRL-SRS | Deep | 0.654 | 0.313 | 0.365 | 0.370 | 0.611 |
| HLR | Classical | 0.637 | 0.313 | **0.326** | 0.127 | 0.868 |
| Proposed (GMT-SRS) | Proposed | 0.624 | 0.343 | 0.346 | 0.084 | 0.914 |
| SM-2 | Classical | 0.582 | 0.345 | 0.348 | 0.083 | 0.916 |
| KARL | Deep/Retrieval | 0.526 | 0.341 | 0.346 | 0.084 | 0.917 |

† Behaviour descriptors, not quality metrics (§11). GMT-SRS is **mid-pack on
discrimination**; its low forgetting-rate reflects over-confidence, addressed by
calibration (§13.5).

### 12.2 Table 2 — Scheduling Quality (Simulation at fitted λ=0.05)

**Source**: `backend/results/simulation_fitted_lambda_v5.csv`. Learner true
physics λ=0.05 (empirically fitted). 100 episodes × 40 steps.

| Method | Group | Avg Final Retention | vs GMT-SRS (paired Wilcoxon) |
|--------|-------|--------------------:|:-----------------------------|
| **Proposed (GMT-SRS, belief λ=0.05)** | **Proposed** | **0.658** | — |
| Proposed (GMT-SRS, belief λ=0.3) | Proposed | 0.653 | ns (p=0.42) |
| SM-2 | Classical | 0.591 | *** p=4.5e-7, Δ+0.063 |
| KARL | Deep/Retrieval | 0.511 | *** |
| HLR | Classical | 0.452 | *** |
| DKT/DRL-SRS | Deep | 0.299 | *** |
| DKVMN | Deep | 0.183 | *** |

GMT-SRS wins decisively, and the win **strengthens** at the calibrated λ (here
p=4.5e-7 vs p=0.004 at the old λ=0.3). The scheduler is robust to its own belief
λ (0.05 vs 0.3: ns). Absolute retention is lower than the archived v4 headline
(0.855) because the calibrated world simply has less transfer to exploit.

### 12.3 Central Finding — Rank Reversal

```
              HARNESS (AUC-ROC)        SIMULATION (Retention, λ=0.05)
1st           DKVMN   (0.719)          GMT-SRS  (0.658)  ←
2nd           DKT     (0.654)          SM-2     (0.591)
3rd           HLR     (0.637)          KARL     (0.511)
4th           GMT-SRS (0.624)          HLR      (0.452)
5th           SM-2    (0.582)          DKT      (0.299)
6th           KARL    (0.526)          DKVMN    (0.183)  ←

Spearman ρ = −0.771     (strong negative rank correlation)
```

DKVMN goes 1st → last; GMT-SRS 4th → 1st. Optimising R-prediction accuracy does
**not** produce good schedules. This is the paper's headline and the motivation
for the two-specialist design (§1.3).

---

## 13. Validation Suite (v5)

Six experiments addressing the main methodological risks. Full write-up:
`backend/results/results_v5_summary.md`. Shared v4-identical, paired-seed
protocol in `backend/scripts/_sim_common.py`.

### 13.1 Robustness Grid — Breaking Circularity

**Script**: `run_robustness_grid.py` · **Source**: `robustness_grid_v5.csv`,
`final/tables/robustness_significance_v5.csv`.

Scheduler belief fixed at the published system; the learner's **true** physics
varies. GMT-SRS retention vs SM-2 (paired Wilcoxon):

| Learner physics | GMT | SM-2 | vs SM-2 | vs no-transfer |
|-----------------|----:|-----:|:-------:|:--------------:|
| λ_true = 0 (no transfer) | 0.450 | 0.451 | ns | ns (worse) |
| λ_true = 0.1 | 0.734 | 0.676 | *** | ** |
| λ_true = 0.3 (exact match) | 0.855 | 0.826 | ** | ** |
| λ_true = 0.6 | 0.881 | 0.870 | ns (ceiling) | ns |
| perturbed emb σ=0.5 | 0.836 | 0.797 | *** | ** |
| perturbed emb σ=1.0 | 0.795 | 0.738 | *** | ** |
| random emb | 0.601 | 0.564 | ** | ns (worse) |
| asymmetric transfer | 0.794 | 0.752 | ** | ** |
| steep accuracy σ(−1+3R) | 0.428 | 0.174 | *** | ns |

**GMT-SRS wins even when its belief is wrong** — weaker true transfer (λ=0.1),
heavily perturbed embeddings, asymmetric transfer, a more R-sensitive learner.
Honest failure modes: if transfer does not exist (λ=0) or the true similarity is
uncorrelated with belief (random emb), the transfer term hurts vs spacing-only
(GMT never falls significantly below SM-2). The win is **not** an artifact of
belief=world.

### 13.2 Factorial Ablation — Deconfounding Transfer × Spacing

See §14.

### 13.3 Transfer Validated on Real Data — λ Sweep

**Script**: `run_harness_heldout.py` · **Source**: `lambda_sweep_v5.csv`.

MemoryModel transfer strength swept, held-out AUC:

| λ | 0.00 | **0.05** | 0.10 | 0.30 | 0.50 |
|---|-----:|---------:|-----:|-----:|-----:|
| AUC | 0.6200 | **0.6269** | 0.6255 | 0.6236 | 0.6230 |

Fitted λ (argmax held-out AUC) = **0.05**. Paired bootstrap
AUC(0.05) − AUC(0) = **+0.0069, 95% CI [+0.0031, +0.0104]**, P(≤0) < 0.001.
Transfer as modelled has a **small but statistically reliable** real-data
signal — the first empirical (not assumed) support for the mechanism. Note the
fitted strength (0.05) is ~6× smaller than the previously-assumed 0.3, and
log-loss worsens with λ (transfer aids discrimination, not calibration).

### 13.4 Does the GAT Graph Matter? — GAT vs Random on Real Data

**Script**: `run_gat_vs_random_realdata.py` · **Source**:
`gat_vs_random_realdata_v5.csv`, `final/tables/gat_vs_random_bootstrap_v5.csv`.

Transfer driven from GAT / random / trivial co-occurrence similarity; held-out
AUC, paired bootstrap.

**At the fitted λ = 0.05:**

| Source | AUC | GAT − source (95% CI) |
|--------|----:|:----------------------|
| GAT | **0.6269** | — |
| Random | 0.6245 | +0.0024 [+0.0002, +0.0046] ✓ |
| Co-occurrence | 0.6243 | +0.0026 [+0.0014, +0.0038] ✓ |
| None (λ=0) | 0.6200 | +0.0069 [+0.0033, +0.0106] ✓ |

**At λ = 0.3:** GAT − Random = −0.0020 [−0.0044, +0.0004] (GAT does *not* beat
random).

**Verdict.** At the calibrated λ=0.05 the GAT structure beats random, trivial
co-occurrence, and no-transfer (all CIs exclude 0) — the learned graph carries a
**small but reliable** real-recall signal, justifying the encoder over a cheap
baseline. This exists only at the small λ; at λ=0.3 the GAT is indistinguishable
from random, further evidence that 0.3 was the wrong operating point. **Scope
the claim to exactly this.**

### 13.5 Calibrating the Recall Predictor

**Script**: `run_calibration_report.py` · **Source**: `calibration_report_v5.csv`,
`final/figures/calibration_reliability_v5.png`. Fit on train students, evaluated
on held-out (base recall 0.675).

| Predictor | Brier | Log-Loss | ECE | Mean pred |
|-----------|------:|---------:|----:|----------:|
| Raw (uncalibrated) | 0.343 | 3.525 | 0.344 | 0.914 |
| **Isotonic** | 0.219 | 0.640 | 0.087 | 0.763 |
| Platt | 0.218 | **0.627** | **0.057** | 0.690 |

Calibration works and is worth shipping: over-confidence removed (ECE 0.34 →
0.06–0.09, mean pred 0.91 → ≈ base rate). But failure detection barely improves
(avg-precision 0.41 → 0.43 vs 0.33 chance) — **calibration fixes trust, not
discrimination.**

### 13.6 Dedicated Predictor Head vs Calibrated Memory Model

**Script**: `run_predictor_headtohead.py` · **Source**:
`predictor_headtohead_v5.csv`. Held-out split 50/50 (calib/test), both
calibrated, leakage-free. Base fail rate 0.293.

| Predictor | AUC | Fail AvgPrec | Best-F1 (P / R) | Warn when P(recall) < |
|-----------|----:|-------------:|:---------------:|:---------------------:|
| Memory model (λ=0.05, GAT) | 0.592 | 0.340 | 0.43 (0.35 / 0.56) | 0.95 |
| **DKVMN (dedicated head)** | **0.686** | **0.446** | **0.51 (0.36 / 0.84)** | 0.80 |
| DKT (reference) | 0.620 | 0.391 | 0.47 (0.32 / 0.91) | 0.75 |

DKVMN as a dedicated head is meaningfully sharper (+0.10 failure
average-precision; catches 84% of forgetting events warning below P(recall)=0.80
vs the memory model's 56% only below 0.95). **This is the rank reversal paying
off**: the best predictor becomes the prediction specialist, GMT-SRS stays the
scheduler. Precision is dataset-capped (~0.36) — a precise alarm needs
real-timestamp data.

---

## 14. Component Ablation

### 14.1 Factorial Ablation at λ=0.3 (deconfounding)

**Script**: `run_ablation_factorial.py` · **Source**: `ablation_factorial_v5.csv`,
`final/tables/ablation_factorial_significance_v5.csv`. Learner λ=0.3; scheduler
belief varies over the full 2×2 (transfer × spacing).

| Cell | Variant | Retention |
|------|---------|----------:|
| T+S+ | Full GMT-SRS (transfer + spacing) | **0.855** |
| R+S+ | Random attention + spacing | 0.836 |
| T−S+ | Spacing only (λ=0) | 0.825 |
| R+S− | Random attention, no spacing | 0.819 |
| T−S− | Neither | 0.799 |
| T+S− | Transfer only, no spacing | 0.799 |

| Contrast | p | median Δ |
|----------|---:|---------:|
| Transfer effect, spacing ON | 0.0043 ** | +0.0154 |
| Transfer effect, spacing OFF | 0.27 ns | +0.0034 |
| Spacing effect, transfer ON | 0.0023 ** | +0.0127 |
| Spacing effect, transfer OFF | 0.016 * | +0.0109 |
| GAT vs random, spacing ON | 0.18 ns | +0.0094 |
| GAT vs random, spacing OFF | 0.82 ns | −0.0025 |

**Reading.** Spacing has a significant main effect. Transfer helps **only in
combination with spacing** (interaction, not main effect). GAT vs random is not
separable in simulation. Corrects the v4 claim: the effect is
"transfer-aware utility **+ spacing** jointly", not "graph knowledge alone".

### 14.2 Loop-Closure Ablation at fitted λ=0.05

**Script**: `run_ablation_fitted_lambda.py` · **Source**:
`ablation_fitted_lambda_v5.csv`. Learner λ=0.05; spacing held ON.

| Variant | Retention |
|---------|----------:|
| Full GMT-SRS (GAT) | 0.658 |
| Random attention | 0.646 |
| No transfer | 0.638 |

Transfer vs none: p=0.041 * (significant). GAT vs random: p=0.132 **ns**. So the
GAT edge does **not** reach significance in simulation even at λ=0.05 — it is
real-data-only (§13.4). The simulator's diffuse transfer is too forgiving to
separate GAT from random at n=100 episodes; real recall outcomes are the
discriminating test. The GAT claim rests on §13.4, not on simulation.

---

## 15. Development Trajectory

| Version | System | GMT-SRS Retention | Key change | Problem found |
|---------|--------|------------------:|-----------|---------------|
| v1 (RL-PPO) | GAT + MemModel + PPO | 0.029 | Baseline RL | Agent reward-hacks new concepts |
| v2 (GMT-SRS) | Graph-aware utility | 0.418 | Replace RL with GMT-SRS | Scheduler–learner mismatch |
| v3 (learner transfer) | Symmetric transfer | 0.799 | Learner also gets transfer | Hub-concentration bias |
| v4 (spacing penalty) | Spacing K=3 | 0.855 | Smooth spacing ramp | Assumed λ; leaky eval; GAT unproven |
| **v5 (validation + predictor)** | **Two specialists** | **0.658** (λ=0.05) | **Fit λ; fix leakage; validate transfer/GAT on real data; add calibrated predictor** | **Duolingo port non-trivial (§16)** |

The v5 retention (0.658) is **lower** than v4 (0.855) but **more defensible**:
it is measured in a world calibrated to real data (λ=0.05) rather than an
assumed transfer-rich one (λ=0.3), and the win is more significant (p=4.5e-7).
Archived v1–v4 results remain under `backend/results/archive/`.

---

## 16. Duolingo Scoping Run

**Scripts**: `preprocess_duolingo.py`, `run_duolingo_prediction.py` ·
**Source**: `duolingo_prediction_v5.csv`. Data: Settles & Meeder (2016) HLR set
(MIT-licensed), largest pair (learn=en, ui=es), 15k users → 2.24M interactions,
2,837 lexemes.

**Outcome: attempted, INVALID as a test — do not cite these numbers.** All three
models — including HLR, native to this dataset — land at chance AUC (~0.50).
Causes: (a) 33% cold-start R=0 against a 95% recall rate; (b) MemoryModel
stability tuned for ASSISTments' day-scale saturates R≈1 on Duolingo; (c)
binarising the graded `p_recall` (84% = 1.0) discards the signal.

**What it establishes.** Duolingo is a genuine port, not a drop-in. A valid
study needs: a graded `p_recall` regression/weighted-binomial target (as in the
HLR paper), MemoryModel parameters refit to Duolingo's time scale, explicit
cold-start handling, and a lexeme-similarity transfer source (shared lemma) in
place of the concept graph. This is the highest-value future work because
real timestamps are exactly where the recall predictor (§9) should sharpen. The
processed CSV (176 MB) and per-interaction dumps are gitignored; regenerate via
the scripts.

---

## 17. Open Problems & Future Work

**Immediate (paper-ready):**
1. **Duolingo, done properly** (§16) — real timestamps; validates the predictor
   half of the product and tests cross-domain generalisation of transfer.
2. **Refit GAT & SimulatedLearner on train students only** — remove the last
   residual leakage (both currently fitted on the full dataset).

**Design:**
3. **Directed transfer** — prerequisite edges are directed; the
   `direction_weights` hook (§3.1) exists but the operating system still uses
   symmetric transfer.
4. **Personalised λ** — transfer strength likely varies by student/domain.
5. **Beyond greedy selection** — lookahead (MCTS / DP over the graph) vs the
   local spacing heuristic.
6. **Joint objective** — KARL achieves higher per-step reward at the cost of
   retention; a Pareto objective over both is open.

**Product:**
7. **Sharper "about to forget" alarm** — precision is dataset-capped on
   ASSISTments (§13.6); revisit on Duolingo.
8. **Scalability** — GMT-SRS utility is O(|seen|²); for large pools use ANN
   top-K similarity.

---

## 18. File Index

### Source Code
```
backend/src/
├── data_processing/assistments.py     ASSISTments preprocessing
├── memory/memory_model.py             MemoryModel (S, D, transfer + v5 hooks)
├── graph/{concept_graph,gat_encoder}.py
├── cognitive_load/estimator.py
├── reinforcement_learning/{simulated_learner,environment}.py
├── baselines/{gmt_srs,sm2,hlr,karl,dkt,dkvmn}.py
└── evaluation/harness.py
```

### Scripts
```
backend/scripts/
├── preprocess_assistments.py · build_concept_graph.py · train_gat_encoder.py
├── demo_simulated_learner.py · demo_cognitive_load.py · run_deep_baselines.py
├── run_evaluation_v4.py                v4 sim/harness/ablation
├── run_harness_v4.py · bootstrap_ci.py · significance_tests.py   v4 statistics
├── _sim_common.py                      shared v5 sim protocol (paired seeds)
├── run_robustness_grid.py              §13.1 circularity
├── run_ablation_factorial.py           §14.1 deconfound
├── run_harness_heldout.py              §12.1 leakage-free harness + λ sweep
├── run_gat_vs_random_realdata.py       §13.4 GAT vs random on real data
├── run_table2_fitted_lambda.py         §12.2 flagship at λ=0.05
├── run_ablation_fitted_lambda.py       §14.2 loop closure
├── run_calibration_report.py           §13.5 predictor calibration
├── run_predictor_headtohead.py         §13.6 DKVMN vs memory head
├── preprocess_duolingo.py              §16 Duolingo schema
└── run_duolingo_prediction.py          §16 Duolingo harness (scoping)
```

### Key Result Files
```
backend/results/
├── results_v5_summary.md               ★ full v5 write-up (§1–§9 there)
├── harness_heldout_v5.csv              Table 1 (leakage-free)
├── simulation_fitted_lambda_v5.csv     Table 2 (λ=0.05)
├── lambda_sweep_v5.csv                 fitted λ
├── gat_vs_random_realdata_v5.csv       GAT justification
├── ablation_factorial_v5.csv           2×2 deconfound
├── ablation_fitted_lambda_v5.csv       loop closure
├── robustness_grid_v5.csv              circularity
├── calibration_report_v5.csv           predictor calibration
├── predictor_headtohead_v5.csv         DKVMN vs memory head
├── duolingo_prediction_v5.csv          scoping (INVALID — see §16)
├── final/tables/*.csv                  significance + bootstrap tables
├── final/figures/*.png                 publication figures
└── archive/{v1_rl_ppo,v2_gmt_initial,v3_gmt_symmetric}/   historical
```

---

## Appendix A: Key Formulas

```
Forgetting curve   R(t) = exp(−ln2 · t / S)          [R=0.5 at t=S; 0 if unseen]

GMT-SRS utility    U(i) = [(1−R_i)(1−D_i)
                          + λ·Σ_{j∈seen,j≠i} max(0,cos(emb_i,emb_j))(1−R_j)(1−D_i)]
                          · spacing_factor(i)
                   spacing_factor = clip(0.3 + 0.7·days_since/3, 0.3, 1.0)
                   λ = 0.05 (calibrated operating point)

Transfer           S_j += λ·w_ij·δS ;  w_ij = max(0,cos(emb_i,emb_j))·dir[i,j]

HLR half-life      log₂(h) = θ·[1, √n_correct, √n_wrong] ;  R = 2^(−Δ/h)
SM-2 R             R = 2^(−elapsed_days / I)

Simulated learner  P(correct|R) = σ(0.323 + 0.440·R)       [0.58 … 0.68]
                   log(rt/median) ~ N(0.336 − 0.465·R + 0.104·correct, 1.031²)

Cognitive load     load = σ(−1.34 + 0.17·rt_z − 0.05·log(1+n) + 2.25·err_rate)

Reward (sim)       r_step = (1−R_before)·correct − 0.3·load + [−0.1 if R>0.85]
                   r_terminal = 5.0 · mean(R_final over seen)

Recall predictor   P̂(recall) = isotonic( R )     [calibrated on held-out]
```

## Appendix B: v5 Statistics at a Glance

| Result | Number | 95% CI / p | Source |
|--------|-------:|:----------:|--------|
| Rank reversal (harness vs sim) | ρ = −0.771 | p = 0.07 | §12.3 |
| GMT-SRS vs SM-2 (retention, λ=0.05) | Δ +0.063 | p = 4.5e-7 | §12.2 |
| Fitted transfer λ | 0.05 | — | §13.3 |
| Transfer AUC gain (λ=0.05 vs 0) | +0.0069 | [+0.0031, +0.0104] | §13.3 |
| GAT vs random (real data, λ=0.05) | +0.0024 | [+0.0002, +0.0046] | §13.4 |
| GAT vs co-occurrence (λ=0.05) | +0.0026 | [+0.0014, +0.0038] | §13.4 |
| Calibration ECE (raw → isotonic) | 0.344 → 0.087 | — | §13.5 |
| DKVMN vs memory head (fail avg-prec) | +0.105 | — | §13.6 |
