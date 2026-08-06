# Project Timeline

How this project progressed — from a spaced-repetition study app, to a
reinforcement-learning experiment, to a graph-aware scheduler, and finally to a
critically-validated **two-specialist system** with a deliberately narrowed set
of claims.

This document is the narrative arc. For the technical reference see
[`RESEARCH_REFERENCE.md`](RESEARCH_REFERENCE.md); for the full v5 experiment
write-up see [`backend/results/results_v5_summary.md`](backend/results/results_v5_summary.md).

---

## At a Glance

| Era | When | What it was | What changed the intent |
|-----|------|-------------|-------------------------|
| 1. The Product | Apr 2026 | A GRE-vocab spaced-repetition study app (SM-2, Next.js) | — (starting premise) |
| 2. Pivot to Research | May–Jun 2026 | Backend reset; research pipeline built on ASSISTments | "Can we beat classical SRS with a smarter scheduler?" |
| 3. The v1→v4 Iteration | Jun 2026 | RL-PPO → GMT-SRS utility → transfer fix → spacing | Each version fixed the previous one's failure mode |
| 4. Critical Review & v5 | Jul 2026 | Validation suite, honest scoping, two-specialist reframe | Claims narrowed; headline changed to "prediction ≠ scheduling" |

---

## Era 1 — The Product (April 2026)

**Intent.** Build a real product: a personalised learning app that uses spaced
repetition to help people remember, and nudges them — *"you're about to forget
concept X, revise it."* The first concrete application was GRE vocabulary.

**What was built.**
- A Next.js frontend (landing page, study UX, flashcards, a concept graph view).
- An **SM-2 memory engine** — the classic 1987 SuperMemo algorithm — as the
  scheduling brain.
- Data models and a study loop.

**The premise at this stage** was simple and unquestioned: a good SRS app needs
to (a) predict what a learner is about to forget and (b) schedule reviews
accordingly, and SM-2 is a reasonable engine for both.

*Commits: `0a97b09` … `48fe968` (Apr 2–24, 2026). The frontend remains in the
repo as future product scope; all subsequent work is in `backend/`.*

---

## Era 2 — Pivot to Research (May–June 2026)

**The turn.** In late May the backend was reset (`015d039 clear: empty backend
folder`) and the project pivoted from "ship an app" to "is there a *better*
scheduler worth publishing?" The product question became a research question.

**Intent / scientific claim (v0).**
> Classical schedulers (SM-2, HLR) pick whatever concept is closest to being
> forgotten — a greedy **argmin-R** rule. This ignores **cross-concept
> transfer**: reviewing concept A also strengthens related concepts B, C, D. A
> scheduler that models the concept-dependency graph should schedule better.

**What was built** (landed together `e5142ba` … `8ceb2c9`, Jun 7 2026):
- A real dataset: **ASSISTments 2009–2010** (251,405 interactions, 4,151
  students, 101 math concepts).
- A **memory model** (stability + difficulty, Ebbinghaus forgetting curve).
- A **concept graph** (curated K-12 prerequisite DAG + data-driven edges).
- A **GAT encoder** producing concept embeddings.
- A **cognitive-load estimator** and a **simulated learner** for a simulation
  testbed.
- An **evaluation harness** (two tasks: R-prediction accuracy, and scheduling
  quality in simulation).
- Baselines: SM-2, HLR, KARL, DKT, DKVMN.

---

## Era 3 — The v1→v4 Research Iteration (June 2026)

Four versions, each diagnosing and fixing the previous one's failure mode. The
metric of record was **average final retention** in simulation.

### v1 — RL-PPO (retention 0.029)
**Intent:** train a PPO reinforcement-learning agent to discover a scheduling
policy. **Finding:** the agent reward-hacked — it kept introducing brand-new
concepts (R=0 → maximum per-step reward) without ever consolidating them.
Greedy memory-only scheduling beat it 15×. **Lesson:** the RL framing was the
wrong tool; the reward was gameable.

### v2 — GMT-SRS utility (retention 0.418)
**Change:** replace the RL agent with a deterministic **graph-aware utility
function** — pick the review maximising direct + transfer retention gain.
**Finding:** the ablation *inverted* (no-transfer beat full transfer) because the
scheduler believed in transfer but the simulated learner's memory did not —
a **scheduler–learner mismatch**.

### v3 — Symmetric transfer (retention 0.799)
**Change:** make the simulated learner's memory *also* propagate transfer, so
belief and world agreed. **Finding:** retention roughly doubled, but the
scheduler over-selected high-centrality **hub concepts**, wasting reviews.

### v4 — Spacing penalty (retention 0.855)
**Change:** add a smooth spacing penalty so a just-reviewed concept is
temporarily deprioritised. **Result:** GMT-SRS reached 0.855, ranking **1st** in
scheduling — and the story looked finished.

**Retention progression:** 0.029 → 0.418 → 0.799 → 0.855.

*At the end of Era 3 the claim was: "GMT-SRS, our graph-aware transfer scheduler,
achieves the best retention." It looked publishable. It wasn't yet — for reasons
Era 4 uncovered.*

---

## Era 4 — Critical Review & the v5 Validation Suite (July 9, 2026)

A top-to-bottom technical and scientific review of the finalised v4 system
surfaced four problems that a competent reviewer would reject on. The rest of
this era was fixing them honestly — which changed both the results and the
project's central claim.

### The four problems found
1. **Circularity.** The simulated "world" was built from the *same* memory model
   and transfer parameters GMT-SRS used, so it winning was close to tautological.
2. **A confound and a null result.** The v4 ablation disabled transfer *and*
   spacing together, and the one clean contrast (GAT vs random attention) was
   **not significant** (p=0.185) — undermining the "graph" in the method's name.
3. **Assumed physics.** The transfer strength λ=0.3 was hand-set, never fitted;
   the transfer effect had never been validated on real data.
4. **Leaky evaluation + synthetic time.** The harness evaluated deep baselines on
   students they were trained on, and all timestamps were interpolated from
   `order_id`, not real.

### What the validation experiments found

| Experiment | Question | Finding |
|------------|----------|---------|
| **Robustness grid** | Does GMT-SRS win only when its belief matches the world? | **No** — it wins even with wrong λ, perturbed/asymmetric embeddings, a steeper learner. The circularity does not explain the win. |
| **Factorial ablation** | Is it transfer or spacing doing the work? | Spacing has its own effect; transfer helps *only with* spacing; GAT-vs-random stays ns in simulation. |
| **Held-out harness** | Leakage-free accuracy? | All AUCs drop, ranking unchanged. Numbers are now defensible. |
| **λ sweep (real data)** | What transfer strength fits reality? | **λ ≈ 0.05** — 6× smaller than assumed. Transfer *does* improve real-recall prediction (AUC +0.0069, CI excludes 0). |
| **Fitted-λ Table 2** | Does the win survive recalibration? | It **strengthens** — GMT-SRS vs SM-2 goes from p=0.004 to **p=4.5e-7**. |
| **GAT vs random (real data)** | Is the learned graph worth anything? | At λ=0.05, **yes** — GAT beats random, trivial co-occurrence, and no-transfer (small but CIs exclude 0). Only at the calibrated λ. |
| **Calibration** | Can the recall probability be trusted? | Yes — over-confidence removed (ECE 0.34 → 0.06). But it fixes *trust*, not *discrimination*. |
| **Predictor head-to-head** | Best "about to forget" signal? | A dedicated **DKVMN** head beats the memory model (+0.10 failure detection), but precision is dataset-capped on ASSISTments. |

### The finding that changed the intent

The most important result was not "our scheduler wins." It was that
**being good at predicting recall is almost unrelated to being good at
scheduling** — across six methods the rank correlation between prediction
accuracy and scheduling quality is **Spearman ρ = −0.771**. The best predictor
(DKVMN) is the worst scheduler; GMT-SRS is mid-pack at prediction but 1st at
scheduling.

### How the intent evolved (and why it isn't spin)

The rank reversal initially looked like it *undercut* the product premise
("predict what you'll forget, then remind"). The resolution reframed the whole
system rather than abandoning the goal:

> **Prediction and scheduling are different skills, so the system uses two
> specialists** — a transfer-aware **scheduler** (GMT-SRS) for *what to review
> next*, and a calibrated **recall predictor** (DKVMN + calibration) for *what's
> about to be forgotten*. Each model does the job it is measurably best at.

This kept the product intact (the "about to forget" nudge lives in the predictor
head) while turning the uncomfortable finding into the system's organising
principle. The rank reversal moved from *threat* to *design rationale*.

### Duolingo — attempted, scoped out

Because ASSISTments timestamps are synthetic, the real test of the prediction
half is real-timestamp data. The Duolingo HLR dataset (13M traces) was
downloaded and a first run attempted — but the naive port was **invalid** (even
HLR, native to that data, scored at chance, due to a binarised target,
cold-starts, and parameters tuned for a different time scale). This correctly
established that Duolingo is a genuine port and future work, not a drop-in — and
stopped an over-claim before it happened.

*Commits: `9a46811` … `97cf9e7` (Jul 9 2026): statistics layer, transfer hooks,
simulation experiments, real-data validation, predictor component, Duolingo
scoping, and the documentation rewrites.*

---

## How the Central Claim Evolved

| Phase | The claim | Status by end of project |
|-------|-----------|--------------------------|
| Era 1 | "SM-2 powers a good study app." | Superseded — product scope preserved in `frontend/`. |
| Era 2 | "A graph-aware scheduler should beat argmin-R." | Hypothesis. |
| v1 | "An RL agent can learn a better schedule." | **Rejected** — reward hacking. |
| v2–v4 | "GMT-SRS achieves the best retention." | True, but on assumed params and a circular simulator. |
| v5 | "Prediction ≠ scheduling; a two-specialist system does both, and GMT-SRS wins robustly when transfer is real." | **Established / scoped** — see the honest table in `RESEARCH_REFERENCE.md` §1.4. |

Notably, the headline retention **dropped** from 0.855 (v4) to 0.658 (v5) — not
because the method got worse, but because it is now measured in a world
calibrated to real data (λ=0.05) instead of an assumed transfer-rich one, and
the win is *more* statistically significant there.

---

## Current State (as of July 2026)

- **Scheduler (Specialist 1):** GMT-SRS at λ=0.05 — best retention (p=4.5e-7 vs
  SM-2), robust to mis-specified assumptions, transfer validated on real data.
- **Predictor (Specialist 2):** calibrated DKVMN recall head — trustworthy
  probabilities and the sharpest available forgetting signal; precision limited
  by the ASSISTments dataset.
- **Claims:** deliberately narrowed and each scoped to a named result
  (`RESEARCH_REFERENCE.md` §1.4). The GAT contribution is stated as small and
  real-data-only; behaviour descriptors are no longer presented as wins.
- **Evidence:** eight v5 experiments, all committed with per-run result files
  and significance/bootstrap tables.

## What's Next

1. **Duolingo, done properly** — graded-recall target, refit parameters,
   cold-start handling, lexeme-similarity transfer. This is where the *prediction*
   half of the product should sharpen, and where transfer can be tested for
   cross-domain generalisation.
2. **Remove residual leakage** — refit the GAT encoder and simulated learner on
   the train-student split only.
3. **Product** — surface the two specialists in the app (`frontend/`): the
   scheduler for the review queue, the calibrated predictor for the "about to
   forget" nudge.

---

*Full technical detail: [`RESEARCH_REFERENCE.md`](RESEARCH_REFERENCE.md) ·
Experiment write-up: [`backend/results/results_v5_summary.md`](backend/results/results_v5_summary.md) ·
Archived v1–v4 results: `backend/results/archive/`.*
