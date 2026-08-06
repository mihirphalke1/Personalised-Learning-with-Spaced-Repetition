# Prediction ≠ Scheduling

A research repository studying spaced-repetition scheduling and knowledge tracing.

The central finding: **predicting whether a learner will recall an item is not
the same problem as deciding what to schedule next, and better recall predictors
are often worse schedulers.** Across a pre-registered panel of ten methods
(classical schedulers SM-2, Leitner, HLR, FSRS and deep KT models DKT, DKVMN,
SAKT, AKT), recall-prediction accuracy anti-correlates with scheduling quality
(Spearman ρ between −0.81 and −0.93) under three structurally independent
simulators, and the direction of the effect replicates on 298k real Anki reviews
with no simulator at all. The contribution is an analysis, not an algorithm.

## The paper

- **Manuscript:** [`backend/results/final/Prediction_not_Scheduling_v1.docx`](backend/results/final/Prediction_not_Scheduling_v1.docx)
  (built from prose in [`backend/scripts/build_paper_docx.py`](backend/scripts/build_paper_docx.py))
- **Markdown draft:** [`backend/PAPER_DRAFT_v1.md`](backend/PAPER_DRAFT_v1.md)
- **Formal theory:** [`backend/PAPER_THEORY_v1.md`](backend/PAPER_THEORY_v1.md) —
  the recall model `logit p = m − c·g(t)` (level vs. slope) and the propositions
  that explain why prediction and scheduling decouple
- **Related work / contributions:** [`backend/PAPER_RELATED_WORK_v1.md`](backend/PAPER_RELATED_WORK_v1.md),
  [`backend/PAPER_CONTRIBUTIONS_v1.md`](backend/PAPER_CONTRIBUTIONS_v1.md)
- **Claim-to-source map:** [`backend/CLAIMS_AND_SOURCES.md`](backend/CLAIMS_AND_SOURCES.md)

## How the project got here

This started as a spaced-repetition study app and became a research project. The
narrative arc is in [`TIMELINE.md`](TIMELINE.md); the technical reference for the
pipeline, models, and experiments is in [`RESEARCH_REFERENCE.md`](RESEARCH_REFERENCE.md).

## Repository layout

```
backend/          Research pipeline (Python) — the main body of work
├── src/          Schedulers, memory models, simulators, baselines
├── scripts/      Experiments, evaluation harness, figure and paper generation
├── results/      Result sets, figures, and the final manuscript
├── data/         Dataset loaders (raw/processed data is gitignored)
└── README.md     Pipeline details and full reproduction commands
TIMELINE.md       How the project evolved, and why the claims narrowed
RESEARCH_REFERENCE.md   Technical reference for the system and experiments
```

## Reproducing the results

All experiment and evaluation commands live in
[`backend/README.md`](backend/README.md). The raw ASSISTments and Duolingo data
are not tracked (see `.gitignore`); the backend README documents how to fetch and
preprocess them.

## Frontend prototype

An earlier interactive UI is not part of the research and lives on separate
branches rather than `main`:

- `feat/frontend-nextjs` — the Next.js prototype (snapshot from this line of work)
- `frontend` — a Vite + React + TypeScript rewrite
- `feat/frontend` — a fuller Vite monorepo variant

Pick up whichever branch you want to continue; `main` stays research-only.
