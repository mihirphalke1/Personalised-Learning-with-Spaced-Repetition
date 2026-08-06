# Prediction ≠ Scheduling — Research Pipeline (Backend)

Code and experiments for the paper *Prediction ≠ Scheduling: Why Better
Knowledge-Tracing Models Make Worse Spaced-Repetition Schedulers*.

The manuscript is at
[`results/final/Prediction_not_Scheduling_v1.docx`](results/final/Prediction_not_Scheduling_v1.docx);
the formal theory is in [`PAPER_THEORY_v1.md`](PAPER_THEORY_v1.md) and the markdown
draft in [`PAPER_DRAFT_v1.md`](PAPER_DRAFT_v1.md).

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
Optimising for AUC therefore invests in the wrong quantity. The propositions and
proofs are in [`PAPER_THEORY_v1.md`](PAPER_THEORY_v1.md).

---

## Evidence spine

| Component | What it shows | Script(s) |
|-----------|---------------|-----------|
| Synthetic frontier | With the true slope known, the AUC-optimal fit recovers only a fraction of it; scheduling loss and prediction loss trade off (ρ = −1.0). | `run_theory_frontier.py` |
| Method panel × simulators | Prediction/scheduling anti-correlation across ten methods under three independent simulators. | `run_phase1_gate.py`, `run_phase2b_independent_sim.py`, `run_phase2c_actr_sim.py` |
| Cross-dataset decomposition | Recall variance is dominated by *who*/*what*, not *when*, across four datasets. | `run_mechanism_crossdataset.py` |
| Real-data direction check | On 298k Anki reviews, a strong recall predictor has ~zero de-confounded scheduling value. | `run_anki_prediction.py`, `run_anki_ope.py` |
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

## Reproducing the results

All commands run from `backend/` with the venv active. Raw datasets are not
tracked (see the repo `.gitignore`); preprocess them first.

```bash
source venv/bin/activate

# 0. Preprocess raw data → data/processed/
python scripts/preprocess_assistments.py
python scripts/preprocess_duolingo.py          # optional second real dataset

# 1. Fit the memory / recall models used by the simulators and analyses
python scripts/fit_memory_model.py
python scripts/fit_anki.py                      # real Anki reviews
python scripts/fit_duolingo.py
python scripts/fit_dsr.py

# 2. Core theory experiments
python scripts/run_theory_frontier.py           # synthetic known-slope frontier
python scripts/run_shortcut_ablation.py         # who/what vs when double dissociation
python scripts/run_mechanism_crossdataset.py    # variance decomposition across datasets

# 3. Panel × independent simulators
python scripts/run_phase1_gate.py
python scripts/run_phase2b_independent_sim.py    # BKT simulator
python scripts/run_phase2c_actr_sim.py           # ACT-R simulator

# 4. Real-data direction check (Anki, no simulator)
python scripts/run_anki_prediction.py            # held-out recall AUC
python scripts/run_anki_ope.py                   # de-confounded (FWL) scheduling value

# 5. Statistics, figures, and the manuscript
python scripts/bootstrap_ci.py
python scripts/significance_tests.py
python scripts/generate_figures_v6.py
python scripts/build_paper_docx.py               # writes results/final/*.docx
```

Result artifacts land in `results/` (aggregates and CSVs are tracked; large
per-interaction dumps are gitignored). Superseded v1–v5 runs are in
`results/archive/` and `scripts/archive/`.

---

## Directory structure

```
backend/
├── data/
│   └── processed/              concept_graph.pkl, concept_id_map.csv (raw data gitignored)
├── src/
│   ├── baselines/              the ten methods + spacing_policy
│   ├── memory/                 recall / forgetting model with cross-concept transfer
│   ├── graph/                  concept co-occurrence graph + GAT encoder
│   ├── cognitive_load/         load estimator
│   ├── data_processing/        dataset loaders
│   ├── evaluation/             scheduling + prediction harness
│   └── reinforcement_learning/ three independent simulators + environment
├── scripts/                    experiments, statistics, figures, paper builder
│                               (older v1–v5 runs under scripts/archive/)
├── results/
│   ├── final/                  manuscript docx + figures/v6/
│   └── archive/                v1–v5 result sets
├── PAPER_THEORY_v1.md          formal model and propositions
├── PAPER_DRAFT_v1.md           markdown manuscript
├── PAPER_RELATED_WORK_v1.md
├── PAPER_CONTRIBUTIONS_v1.md
└── CLAIMS_AND_SOURCES.md       every claim mapped to its source
```

---

## Contributions

1. **A theory** for why prediction and scheduling decouple (level vs. slope, and
   the non-identifiability of the slope under competent scheduling).
2. **Scheduling Competence (SC)** — a de-confounded (Frisch–Waugh–Lovell) metric
   that isolates the scheduling-relevant *when* signal from *who*/*what*, with its
   own stated limitation (low power on already competently-scheduled logs).
3. **A Scheduler-Centric Evaluation Protocol (SCEP)** for reporting scheduling
   quality separately from prediction AUC (secondary).

See [`PAPER_CONTRIBUTIONS_v1.md`](PAPER_CONTRIBUTIONS_v1.md). For the project's
full history — from study app to this analysis — see
[`../TIMELINE.md`](../TIMELINE.md) and [`../RESEARCH_REFERENCE.md`](../RESEARCH_REFERENCE.md).
