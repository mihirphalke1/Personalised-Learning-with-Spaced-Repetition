# Prediction Is Not Scheduling — Research Pipeline (Backend)

Code and saved results for the paper *Prediction Is Not Scheduling: Evaluating
Knowledge Tracing Models for Spaced Repetition*. See the top-level README for the
repository layout.

---

## The claim

Knowledge tracing (KT) is measured almost entirely by next-answer prediction
accuracy (AUC), and that accuracy is increasingly proposed as the engine for
review scheduling. We show the two objectives come apart. Across a pre-registered
panel of ten recall-estimating methods, prediction accuracy **anti-correlates**
with scheduling quality (Spearman ρ between −0.81 and −0.93; −0.73 under a
conservative fair-policy control), and the direction of the effect replicates on
298k real Anki reviews with no simulator at all: a strong but time-blind recall
predictor (held-out AUC 0.645) has effectively zero de-confounded scheduling
value.

This is an analysis, not a new scheduler. An earlier graph-memory scheduler
(GMT-SRS) and a learned transfer operator of our own are included, and both **fail
their tests** once the simulator's own assumptions are removed. That negative
ledger is the point: you cannot close the gap by "just training a better model."

---

## Why the two objectives decouple

We model recall as

```
logit p(t) = m − c · g(t)
```

where `m` is the **level** (learner ability minus item difficulty — the *who* and
*what*), `c` is the per-item forgetting **slope** (the *when*), and `g` is a
monotone forgetting kernel. Prediction accuracy is dominated by `m`, which is
large and easy to estimate observationally. Scheduling needs `c`, whose signal is
small in observational logs and, under a competent scheduler, is partly
**non-identifiable** because reviews cluster near the retrievability threshold.
Optimising for AUC therefore invests in the wrong quantity.

---

## Evidence spine

| Component | What it shows | Script(s) |
|-----------|---------------|-----------|
| Synthetic frontier | With the true slope known, the AUC-optimal fit recovers only a fraction of it; scheduling loss and prediction loss trade off (ρ = −1.0). | `run_theory_frontier.py` |
| Method panel × simulators | Prediction/scheduling anti-correlation across ten methods under three independent simulators. | `run_phase1_gate.py`, `run_phase2b_independent_sim.py`, `run_phase2c_actr_sim.py` |
| Cross-dataset decomposition | Recall variance is dominated by *who*/*what*, not *when*, across four datasets. | `run_mechanism_crossdataset.py` |
| Real-data direction check | On 298k Anki reviews, a strong recall predictor has ~zero de-confounded scheduling value. | `run_anki_ope.py` |
| Shortcut ablation | Double dissociation: removing *who*/*what* craters prediction but not scheduling competence. | `run_shortcut_ablation.py` |

The three simulator families are structurally independent so the result cannot be
an artifact of any one model's assumptions:
`reinforcement_learning/simulated_learner.py` (continuous stability/difficulty),
`bkt_learner.py` (Bayesian Knowledge Tracing), and `actr_learner.py` (ACT-R
base-level activation).

---

## Method panel

Ten recall-estimating methods in `src/baselines/`:

| Family | Methods |
|--------|---------|
| Classical SRS | `sm2`, `leitner`, `hlr`, `fsrs` |
| Deep KT | `dkt`, `dkt_forget`, `dkvmn`, `sakt`, `akt` |
| Retrieval / graph | `karl`, `gmt_srs` (our earlier scheduler, in the negative ledger) |

Threshold scheduling for prediction-based methods is in `spacing_policy.py`.

---

---

## Reproducibility

All commands run from `backend/` with the venv active:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install pykt-toolkit==0.0.38     # SAKT/AKT adapters
```

Raw data is not included. Place it where the loaders expect:

- `data/processed/assistments_interactions.csv` (from `scripts/preprocess_assistments.py`)
- `data/processed/duolingo_interactions.csv` (from `scripts/preprocess_duolingo.py`)
- `data/raw/ednet_sample/100000개_featureadd.csv`
- Anki float-delta-t collections listed, with SHA256 hashes, in
  `results/review_revision_20260925/anki_manifest.json`

Run from `backend/`, in this order (each stage writes to its versioned results folder,
so copy the saved results aside before regenerating):

1. `results/review_revision_20260925/README.md`: panel, Anki, mechanism and fitted-model pipelines.
2. `results/seed_policy_20260926/README.md`: `seed_policy.py`, `seed_f3.py`, `seed_summary.py`, `seed_sc.py`, `seed_sc_summary.py`.
3. `scripts/review_revision/audit_*.py`: shared-log diagnostics and corrected figures. These supersede earlier mixed-log SC results.
4. Compare the new summaries with the saved ones. Bootstrap intervals hold weights fixed, and the 81 checkpoint combinations per family are sensitivity settings, not independent datasets.

The paper's figures are saved in each results folder's `figures/` directory (Figure 1 is a hand-drawn schematic with no generator here).

---

## Directory Structure

```
backend/
├── data/processed/             created by the preprocess scripts (not shipped)
├── results/                    see ../README.md
├── ablations/                  simcore.py, metrics.py, panel.py, test_*.py (reproduction checks)
├── src/
│   ├── memory/                 Forgetting curve + cross-concept transfer
│   ├── baselines/              GMT-SRS, SM-2, Leitner, HLR, FSRS, KARL, DKT, DKT-Forget, DKVMN, SAKT, AKT
│   ├── cognitive_load/         Cognitive load estimator
│   ├── reinforcement_learning/ Simulated learners (default, BKT, ACT-R)
│   └── evaluation/             Evaluation harness
└── scripts/                    Experiments, fitting, preprocessing, review_revision/
```

---

---

## Contributions

1. **A theory** for why prediction and scheduling decouple (level vs. slope, and
   the non-identifiability of the slope under competent scheduling).
2. **Scheduling Competence (SC)**, a de-confounded (Frisch–Waugh–Lovell) metric
   that isolates the scheduling-relevant *when* signal from *who*/*what*, with its
   own stated limitation (low power on already competently-scheduled logs).
3. **A Scheduler-Centric Evaluation Protocol (SCEP)** for reporting scheduling
   quality separately from prediction AUC (secondary).
