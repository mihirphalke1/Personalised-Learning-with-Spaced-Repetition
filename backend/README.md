# Personalised Learning with Spaced Repetition — Backend

Research pipeline for **GMT-SRS** (Graph-Memory Transfer Scheduler), a
graph-aware spaced repetition system built on the ASSISTments 2009–2010 dataset.

---

## Research Idea

Classical SRS schedulers (SM-2, HLR) select the concept with the lowest current
retrievability — a greedy argmin-R strategy.  This ignores a well-documented
cognitive phenomenon: reviewing concept A strengthens related concepts B, C, D
through associative memory transfer.

GMT-SRS replaces argmin-R with a graph-aware utility function:

```
U(i) = direct_gain(i) + transfer_gain(i)

direct_gain(i)   = (1 − R_i) · p_correct(i)
transfer_gain(i) = λ · Σ_{j≠i, j∈seen} max(0, cos(emb_i, emb_j)) · (1 − R_j) · p_correct(i)
```

where embeddings come from a Graph Attention Network (GAT) trained on the
ASSISTments concept co-occurrence graph, and λ=0.3 controls transfer strength.
A spacing penalty (linear ramp 0.3→1.0 over 3 days) prevents greedy
hub-concentration on high-centrality nodes.

---

## Architecture

```
ASSISTments data
     │
     ▼
Concept graph (101 nodes, edge = co-occurrence)
     │
     ▼
GAT Encoder  ──→  Node embeddings (101 × 64)
     │                    │
     │                    ▼
     │         MemoryModel  ◄── cross-concept transfer
     │         (stability S, difficulty D per student×concept)
     │                    │
     ▼                    ▼
Harness eval          GMTScheduler.select()
(R-prediction)        (graph-aware utility + spacing)
     │                    │
     ▼                    ▼
AUC-ROC, MAE     SimulatedLearner episodes
Forgetting Rate  → Avg Final Retention
                 → Avg Episode Reward
```

---

## Development Trajectory

| Version | System | GMT-SRS Retention | Key Finding |
|---------|--------|-------------------|-------------|
| v1 | RL-PPO | 0.029 | RL agent failed to learn; reward too sparse |
| v2 | GMT-SRS (graph utility) | 0.418 | Scheduler–learner model mismatch; ablation inverted |
| v3 | + symmetric learner transfer | 0.799 | Mismatch fixed; hub-concentration bias identified |
| **v4** | **+ spacing penalty** | **0.855** | **Hub-concentration fixed; all ablation variants correctly ordered** |

---

## Final Results

**Scheduling quality** (simulation, 100 episodes × 40 steps):

| Method | Avg Final Retention | Rank |
|--------|---------------------|------|
| **GMT-SRS (proposed)** | **0.855** | **1** |
| SM-2 | 0.826 | 2 |
| KARL | 0.731 | 3 |
| HLR | 0.618 | 4 |
| DKT/DRL-SRS | 0.455 | 5 |
| DKVMN | 0.292 | 6 |

**R-prediction accuracy** (harness, 51,787 test interactions):

| Method | AUC-ROC | Forgetting Rate | Avg R at Review |
|--------|---------|-----------------|-----------------|
| DKVMN | **0.756** | 0.223 | 0.661 |
| DKT/DRL-SRS | 0.681 | 0.389 | 0.603 |
| HLR | 0.677 | 0.219 | 0.772 |
| **GMT-SRS** | 0.651 | **0.130** | **0.860** |
| SM-2 | 0.614 | 0.164 | 0.835 |
| KARL | 0.577 | 0.161 | 0.838 |

Full tables and figures: `results/final/`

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

## Baseline Descriptions

| Method | Type | Selection Rule |
|--------|------|----------------|
| **GMT-SRS** | Proposed | argmax U(i) = direct_gain + transfer_gain, with spacing penalty |
| SM-2 | Classical SRS | Exponentially growing intervals after correct review |
| HLR | Classical SRS | Half-life regression on (correct, time_delta) features |
| KARL | Deep/Retrieval | Sentence-transformer concept embeddings + argmin distance to forgotten concepts |
| DKT/DRL-SRS | Deep | LSTM knowledge tracer; argmin P(correct) |
| DKVMN | Deep | Dynamic key-value memory network; argmin P(correct) |

---

## Open Problems

1. **Episode reward vs retention trade-off**: KARL achieves the highest episode
   reward (16.05) by selecting easier items that generate frequent correct
   answers, but sacrifices long-term retention (0.731).  A Pareto-optimal
   objective that jointly maximises both is an open design question.

2. **Transfer asymmetry**: The current model applies the same λ=0.3 to all
   concept pairs weighted by cosine similarity.  Asymmetric transfer (A→B
   stronger than B→A based on prerequisite structure) would better reflect
   actual learning dependencies.

3. **Personalised λ**: Transfer strength varies by student.  A student-specific
   λ learned from interaction history could further improve personalisation.

4. **Beyond greedy selection**: The spacing penalty is a local heuristic.
   A planning-based approach (MCTS or DP over the concept graph) would optimise
   the full K-step lookahead but at higher computational cost.
