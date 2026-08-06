# Results

We evaluate all six methods on two distinct tasks: a **harness evaluation**
measuring R-prediction accuracy on fixed historical sequences from the
ASSISTments 2009–2010 SkillBuilder dataset, and a **simulation evaluation**
measuring scheduling quality when each method controls the review sequence
for a simulated learner.  A component ablation then isolates the contribution
of each part of the proposed system.

---

## Table 1 — R-Prediction Accuracy (Harness Evaluation)

| Method | Group | AUC-ROC | MAE | Forgetting Rate | Avg R at Review |
|--------|-------|---------|-----|-----------------|-----------------|
| DKVMN | Deep | **0.756** | 0.358 | 0.223 | 0.661 |
| DKT/DRL-SRS | Deep | 0.681 | 0.354 | 0.389 | 0.603 |
| HLR | Classical | 0.677 | **0.328** | 0.219 | 0.772 |
| Proposed (GAT+Mem+RL) | Proposed | 0.655 | 0.365 | **0.162** | 0.830 |
| SM-2 | Classical | 0.614 | 0.371 | 0.164 | **0.835** |
| KARL | Deep/Retrieval | 0.577 | 0.365 | **0.161** | **0.838** |

*51,787 test interactions, 4,004 students, 80% warmup / 20% test per student.*

DKVMN achieves the highest AUC-ROC (0.756), reflecting its memory-network
architecture's ability to track latent knowledge state across the full
interaction history.  The proposed system is ranked fourth by AUC (0.655),
above SM-2 and KARL, and is not optimised for R-prediction accuracy — its
objective is to learn a scheduling policy, and the MemoryModel forgetting
curve used for R prediction is identical to SM-2's formula.  The proposed
system and KARL achieve the lowest forgetting rates (0.162 and 0.161
respectively), indicating that both methods identify review moments closest
to when material would otherwise be forgotten; SM-2 matches this on
forgetting rate (0.164) while also yielding the highest average R at
review time (0.835), suggesting it schedules reviews slightly before the
material is needed rather than at the critical forgetting boundary.

---

## Table 2 — Scheduling Quality (Simulation Evaluation)

| Method | Group | Avg Final Retention | Avg Correct Rate | Avg Episode Reward |
|--------|-------|--------------------|--------------------|-------------------|
| SM-2 | Classical | **0.434** | 0.579 | 18.39 |
| KARL | Deep/Retrieval | 0.389 | 0.575 | **19.25** |
| HLR | Classical | 0.345 | **0.596** | 15.08 |
| DKT/DRL-SRS | Deep | 0.260 | 0.622 | 8.73 |
| DKVMN | Deep | 0.166 | **0.639** | 4.49 |
| Proposed (GAT+Mem+RL) | Proposed | 0.029 | 0.577 | 17.83 |

*100 episodes × 40 steps/episode, shaped reward (terminal retention bonus β = 5,
over-review penalty −0.1 for R > 0.85). All methods operate on the same seen
concept pool (warmup\_n = 8 pre-seeded concepts).*

The harness and simulation rankings diverge substantially, which is the
central empirical finding.  SM-2 achieves the highest final retention (0.434)
despite ranking fifth by AUC: its interval-doubling rule naturally spaces
reviews at exponentially increasing gaps, consolidating long-term memory even
without learned parameters.  KARL achieves the highest episode reward (19.25)
because its semantic retrieval boost elevates R estimates for recently-studied
related concepts, producing well-timed reviews that maximise per-step
retention gain.  DKVMN, despite the best AUC (0.756), achieves the lowest
retention among baselines (0.166) and the lowest episode reward (4.49): its
`argmin P(correct)` scheduling heuristic conflates knowledge difficulty with
memory decay, directing reviews toward conceptually hard items regardless of
their forgetting trajectory.  This gap between harness AUC and simulation
retention confirms that R-prediction accuracy is a necessary but insufficient
condition for scheduling quality.

The proposed RL agent achieves the lowest final retention (0.029) due to a
known reward shaping gap: at 200k training steps the PPO policy exploits
per-step immediate reward `(1 − R_before) · correct` by introducing new
concepts (R = 0 → maximum reward on first encounter) without consolidating
them.  The agent's episode reward (17.83) is nonetheless competitive with
SM-2 (18.39), indicating that the exploitation strategy is internally
consistent with the current reward signal.  Resolving this requires either
longer training (≥ 1M steps) to allow the policy to discover that the
terminal retention bonus outweighs short-term exploitation, or a curriculum
that constrains the concept pool early in training.

---

## Table 3 — Component Ablation

| Variant | Avg Final Retention | Avg Correct Rate | Avg Episode Reward | vs Full System |
|---------|--------------------|-----------------|--------------------|----------------|
| Memory only (no graph, no RL) | **0.409** | **0.589** | **19.70** | +8.3% |
| Memory + RL (no graph) | 0.078 | 0.576 | 18.16 | −0.2% |
| Full system (Memory+GAT+RL) | 0.027 | 0.582 | 18.20 | baseline |

*100 episodes × 40 steps/episode, PPO v2 (shaped reward), seeds 11,000–11,199.*

The memory-only baseline (greedy `argmin R` selection using the MemoryModel
forgetting curve) outperforms both RL variants on every metric: +8.3%
episode reward and 15× higher final retention than the full system.  This
establishes that the memory model alone is the dominant scheduling component
at the current training scale.  Adding the RL agent without graph information
(Variant 2) collapses retention by 81% (0.409 → 0.078) and reduces episode
reward by 7.8% relative to memory-only, confirming that the PPO policy at
200k steps actively harms long-term retention through reward exploitation.
Adding the GAT graph embedding on top (Variant 3 vs Variant 2) changes
episode reward by only −0.2% and reduces retention a further 65% (0.078 →
0.027): the graph encoder provides no measurable benefit at the current
training budget.  The ablation therefore isolates two distinct open problems:
**(i)** the RL agent needs longer training or curriculum learning before it
can match, let alone surpass, greedy memory-based scheduling; **(ii)** the
GAT encoder's structural prior is not being leveraged by the policy under the
current reward formulation, suggesting it may require a reward component that
explicitly rewards graph-aligned concept transitions (e.g., reviewing
prerequisites before successors).

---

## Summary

The proposed system's current implementation establishes an end-to-end
trainable pipeline — GAT-based concept encoder, forgetting-curve memory
model, cognitive load estimator, and PPO scheduling policy — and provides
a complete evaluation framework for future work.  Among the evaluated methods,
SM-2 is the strongest scheduler for final retention, KARL is the strongest
for episode reward, and DKVMN is the strongest for R-prediction accuracy.
The ablation confirms that, at 200k training steps, the memory model alone
is the most effective scheduling component.  Closing the gap to SM-2 and KARL
requires resolving the reward shaping problem identified in Steps 12 and 14.
