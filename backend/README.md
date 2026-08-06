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
# Activate environment
source venv/bin/activate

# 0. Preprocess raw ASSISTments data → data/processed/
python scripts/preprocess_assistments.py

# 1. Build concept co-occurrence graph
python scripts/build_concept_graph.py

# 2. Train GAT encoder → results/gat_encoder.pt
python scripts/train_gat_encoder.py

# 3. Train SimulatedLearner + CognitiveLoadEstimator
python scripts/demo_simulated_learner.py   # saves results/simulated_learner.json
python scripts/demo_cognitive_load.py       # saves results/cognitive_load_estimator.json

# 4. Train deep baselines (DKT, DKVMN) → results/dkt_sim.pt, dkvmn_sim.pt
python scripts/run_deep_baselines.py

# 5. Run final evaluation (v4) → results/simulation_results_v4.csv etc.
python scripts/run_evaluation_v4.py

# 6. Generate publication figures → results/final/figures/
python scripts/generate_figures_v4.py
```

Expected runtime: steps 2–4 take ~5 min each on CPU; step 5 takes ~2 min.

---

## Directory Structure

```
backend/
├── data/
│   ├── raw/                    ASSISTments 2009-2010 CSV
│   └── processed/              assistments_interactions.csv
├── results/
│   ├── final/
│   │   ├── tables/             harness_results.csv, simulation_results.csv, ablation_results.csv
│   │   ├── figures/            main_results.png, transfer_mechanism.png, ablation.png,
│   │   │                       retention_over_episode.png
│   │   └── narrative.md        Written summary of final results
│   ├── archive/
│   │   ├── v1_rl_ppo/          RL-PPO baseline results
│   │   ├── v2_gmt_initial/     GMT-SRS v2 (scheduler–learner mismatch)
│   │   └── v3_gmt_symmetric/   GMT-SRS v3 (symmetric transfer, hub-concentration)
│   ├── gat_encoder.pt          Trained GAT (embeddings + node_labels)
│   ├── simulated_learner.json
│   ├── cognitive_load_estimator.json
│   ├── dkt_sim.pt
│   └── dkvmn_sim.pt
├── src/
│   ├── memory/
│   │   └── memory_model.py     Forgetting curve + cross-concept transfer
│   ├── baselines/
│   │   ├── gmt_srs.py          GMT-SRS scheduler (proposed)
│   │   ├── sm2.py
│   │   ├── hlr.py
│   │   ├── karl.py
│   │   ├── dkt.py
│   │   └── dkvmn.py
│   ├── cognitive_load/
│   │   └── estimator.py
│   └── reinforcement_learning/
│       ├── simulated_learner.py
│       └── environment.py
└── scripts/
    ├── run_evaluation_v4.py    Main evaluation script (final)
    ├── generate_figures_v4.py  Publication figures
    └── ...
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
