# Prediction Is Not Scheduling: Evaluating Knowledge Tracing Models for Spaced Repetition

Code, result summaries and audit outputs supporting the manuscript. The manuscript
and submission materials are in [`output/jedm/`](output/jedm/).

Across a panel of scheduling methods (SM-2, Leitner, HLR, FSRS, KARL and the deep
knowledge-tracing models DKT, DKVMN, SAKT, AKT, plus controls), recall-prediction
accuracy anti-correlates with scheduling quality in simulation, and the direction
of the effect is checked against real Anki review logs. The contribution is an
evaluation, not a new scheduler.

## Layout

```
backend/
├── src/          Schedulers, baselines, memory models, simulators (GAT checkpoint is shipped in results/)
├── scripts/      Data preprocessing, model fitting, experiments
│   └── review_revision/   Panel, seed-policy and audit pipelines behind the final results
├── ablations/    Simulator core (simcore.py), metrics, and the reproduction tests
├── results/
│   ├── seed_policy_20260926/        Primary common-policy panel
│   ├── figure_table_audit_20260926/ Corrected SC and ablation results, paper figures 1-4
│   ├── review_revision_20260925/    Real-log (Anki) analysis, paper figures 5-9
│   └── *_v6.csv, *.pt, *.json       Inputs the pipelines read (fitted models, v6 panels)
└── requirements.txt
output/jedm/      Final manuscript, submission checklist, supplementary code zip
```

## Reproducing

See [`backend/README.md`](backend/README.md) for setup and the reproduction order.
Raw datasets are not included; obtain them under their original terms.
