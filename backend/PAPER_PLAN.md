# Research Plan — Prediction ≠ Scheduling, and a Learned Causal Transfer Operator

**Target:** ML conference / workshop (NeurIPS / ICML / ICLR main track or an
AI-for-Education workshop). Fallback: EDM / LAK / AIED full paper.
**Scope:** broad — multi-dataset (incl. real-timestamp Duolingo & Anki), wide
method panel, learned transfer operator, causal mechanism study.
**Working root:** `backend/`
**Status:** planning document (v6 program). Supersedes the v5 write-up as the
forward plan; v5 results in `results/results_v5_summary.md` remain the current
evidence base. **No code has changed yet.**

---

## 0. How to read this

This plan turns the v5 body of work (`RESEARCH_REFERENCE.md`) into a paper for an
ML audience. It is organised around **two method contributions** and the
**empirical breadth** that supports them. Each experiment is tied to a specific
claim, dataset, metric, and statistical test in §3 (the claims→evidence table),
so we build against a fixed target and know when a claim is met.

Everything here is scoped by two hard truths carried from v5:

1. **The headline is not yet significant.** The anti-correlation is ρ = −0.771 at
   **p = 0.07** over 6 methods (Appendix B, `RESEARCH_REFERENCE.md`). Widening the
   method panel is not polish — it is what makes the thesis true at α = 0.05.
2. **The scheduling win is simulation-only**, in a simulator that shares memory
   physics with the scheduler. For an ML venue this is the #1 reviewer attack and
   must be addressed with an architecturally-distinct simulator panel **and** an
   off-policy estimate on real logs.

---

## 1. Thesis and contributions

**Thesis.** Recall *prediction* and review *scheduling* are distinct skills that
trade off against each other: models that best predict whether an item will be
recalled tend to schedule reviews worst. The reason is mechanistic — predictors
win by exploiting **observational (non-interventional) shortcuts** (student
ability, answer streaks, item difficulty) that a scheduler cannot act on, because
scheduling requires the **interventional** value of a review, not the
correlational fit to outcomes.

**Contributions (ordered by weight for an ML venue):**

- **C1 — Mechanistic account of the prediction/scheduling anti-correlation.**
  A causal-flavoured explanation validated by ablating shortcut features: removing
  observational shortcuts drops prediction accuracy while leaving (or improving)
  scheduling quality. *(Your proposal #4.)*
- **C2 — A learned, directed, per-pair causal transfer operator.** Replaces the
  hand-set global symmetric cosine transfer with a GAT-parameterised operator
  estimated from held-out recall, controlling for curriculum order and student
  ability. The GAT stops being a bolt-on and becomes the regulariser that makes
  N×N directed effects identifiable from a weak signal. *(Your proposal #5.)*
- **C3 — A shared-representation two-head architecture** (recall head + scheduling
  head on one KT backbone) that makes "two specialists, shared state" literally
  true and localises the anti-correlation to *objectives on a fixed
  representation* rather than two unrelated models.
- **C4 — Breadth + credibility:** the anti-correlation and the operator hold
  across 6–8 datasets spanning math / language / (attempted) engineering, a
  10–12 method panel, and — critically for scheduling — an off-policy /
  counterfactual evaluation on real review logs, not simulation alone.

C1 and C2 are the paper. C3 is the architecture that makes them clean. C4 is the
evidence that they generalise.

---

## 2. What changes vs. the v5 system

| Area | v5 (current) | v6 (this plan) | Why |
|------|--------------|----------------|-----|
| Memory model | Hand-tuned Ebbinghaus (exponential), ASSISTments day-scale, fixed hyperparams | **Fitted DSR** (difficulty/stability/retrievability, power-law forgetting), ~15–20 params fit per dataset by recall log-loss. v5 model kept as a baseline row | v5 model saturates off-domain (Duolingo R≈1, §16); nothing ports until this is fixed. **[Decision 1 ✓]** |
| Backbone | Predictor (DKVMN) and scheduler (memory model) are separate models | **One shared compact recurrent/SSM KT backbone → two heads** (recall, scheduling-utility); fitted DSR is the interpretable physics sub-state | Rich enough to hold the shortcuts C1 ablates; fast across 6 datasets; keeps AKT/SAKT as clean baselines. **[Decision 2 ✓]** |
| Transfer | Global, symmetric, cosine-weighted, λ=0.05 hand-set | **Learned, directed, per-pair, GAT-parameterised, confound-controlled** | v5 effect is ΔAUC +0.0069 — too small and not a method; this is the ML novelty |
| Method panel | 6 methods | **10–12** incl. FSRS, SAKT, AKT, +schedulers | ρ=−0.771 is p=0.07 at n=6; more points is the only way to significance |
| Datasets | ASSISTments 2009 (+ failed Duolingo port) | **6–8 datasets** incl. real-timestamp Duolingo (done right) + Anki/MaiMemo | Cross-domain generalisation; real timestamps for the predictor + OPE |
| Scheduling eval | Simulation only (shared physics) | **Independent simulator family + off-policy eval on real logs** | Kills the circularity attack |

Backward-compat note: v5 defaults stay runnable; v6 is additive (new modules,
new configs). Archived v1–v4 and v5 results are preserved.

---

## 3. Claims → Evidence table (the core planning artifact)

Each row is a claim we intend to make in the paper, the experiment that supports
it, and the bar it must clear. **Status:** ✅ established in v5 · 🟡 partial,
needs strengthening · 🆕 new work.

| # | Claim | Experiment | Datasets | Metric / test | Bar to clear | Status |
|---|-------|-----------|----------|---------------|--------------|--------|
| E1 | Prediction accuracy anti-correlates with scheduling quality | Rank harness-AUC vs scheduling-retention across the method panel | ≥3 (ASSISTments, EdNet, Anki) | Spearman ρ, permutation p | ρ<−0.5 **and p<0.05** | ✅ **gate PASS on ASSISTments** (ρ=−0.806, perm p=0.007, n=10; `run_phase1_gate.py`). Cross-dataset replication pending Phase 3 |
| E2 | The anti-correlation is *mechanistic*: predictors exploit observational shortcuts | Ablate shortcut features (ability, streaks, difficulty) from best predictor | ≥3 | ΔAUC (pred) vs Δretention (sched), paired bootstrap | Pred AUC drops sig.; retention holds/improves | 🆕 (C1) |
| E2b | Is deep-model scheduling failure caused by time-blindness or by the argmin-P proxy? | Add time-aware deep KT (DKT-Forget) whose recall estimate responds to elapsed time; rerun the gate panel | ASSISTments (then ≥3) | Panel position: pred rank vs sched rank; does time-awareness lift scheduling? | — | ⚠️ **DONE, surprising (2026-07-21):** DKT-Forget predicts *better* than DKT (AUC 0.654→0.710) but schedules *worse* (retention 0.299→0.175). **Time-awareness did NOT lift scheduling — the time-blindness hypothesis is refuted.** Anti-correlation robust (ρ=−0.80, perm p=0.005, n=11). Caveat: ASSISTments timestamps are synthetic, so the time signal DKT-Forget can exploit is weak — a *definitive* time-awareness test needs real timestamps (Phase 3). Mechanism now open; the argmin-proxy question is unresolved and needs a proper (non-argmin) deep-model scheduling policy and/or real-ts data. `phase1_5_*_v6.csv` |
| E2c | Is the deep-model scheduling failure a **spacing artifact** of the argmin-P proxy? | Give each deep model GMT-SRS's exact spacing factor over its own recall estimate (`SpacingPolicyScheduler`), rerun sim, recompute ρ | ASSISTments | native argmin-P retention vs fair-spacing retention; panel ρ under fair policy | — | ⚠️ **DONE, partly vindicates the critique (2026-07-21):** spacing lifts every deep model **+0.18 retention on avg** (DKT 0.30→0.52, DKVMN 0.18→0.35) — the proxy *did* handicap them. **But the anti-correlation survives: ρ=−0.727, perm p=0.014 (n=11).** Deep models (except DKT) still rank last even with spacing; none reach the top SRS schedulers. Within deep, the *weakest* predictor (DKT) is the *best* deep scheduler — supports the over-concentration mechanism. **Headline ρ should be the fair-policy −0.73, not the naive-proxy −0.81.** `phase1_6_*_v6.csv` |
| E3 | A learned directed per-pair transfer operator beats hand-set cosine transfer | Fit operator on held-out recall; compare to cosine/random/co-occ | ≥3 incl. real-ts | Held-out recall AUC/logloss, paired bootstrap CI | CI on ΔAUC excludes 0; effect > v5's +0.0069 | 🆕 (C2) |
| E4 | The operator recovers directed prerequisite structure (not just similarity) | Compare learned direction weights to curated prereq DAG | ASSISTments, Eedi | AUC of edge-direction recovery vs graph | > chance, ideally > symmetric baseline | 🆕 (C2) |
| E5 | GMT-SRS gives best long-term retention among schedulers | Simulation at fitted λ | All + sims | Avg final retention, paired Wilcoxon | Sig. vs best baseline (incl. FSRS) | ❌ **REFUTED under independent simulator (2026-07-21):** under BKT, GMT-SRS ranks **5/10**, *loses* to SM-2/Leitner/FSRS/KARL (only beats deep models). The v5 win was home-field advantage (simulator shared GMT's physics). **Retract the "best scheduler" claim; demote GMT-SRS to one point in the analysis.** `phase2b_independent_sim_v6.csv` |
| E6 | The **anti-correlation** survives broken circularity | Independent simulator family (diff. generative model) | sim panel | Spearman ρ under independent family | ρ<−0.5, sig. under ≥1 non-GMT family | ✅ **CONFIRMED (2026-07-21):** under BKT (discrete-knowledge, no shared physics), ρ=**−0.927, perm p=0.0003** — *stronger* than the original sim. Deep predictors still schedule worst, SRS methods best. The anti-correlation is not a simulator artifact. (2nd family optional — the win is already decisive.) `phase2b_correlation_v6.csv` |
| E7 | The scheduling win shows on **real logs** (not just simulation) | Off-policy / counterfactual estimate | Anki/MaiMemo (real decisions+outcomes) | OPE retention estimate + CI | Directional agreement w/ simulation; CI reported | 🆕 (C4, highest-risk) |
| E8 | Cross-concept transfer helps recall prediction on real data | λ / operator sweep, held-out | ≥3 incl. Duolingo | Held-out AUC, bootstrap CI | CI excludes 0 on ≥2 datasets | 🟡 (v5: ASSISTments only, +0.0069) |
| E9 | Calibrated recall probabilities are achievable across domains | Isotonic/Platt on held-out | All | ECE, Brier | ECE < 0.10 post-calibration | ✅ (ASSISTments), 🆕 extend |
| E10 | A *sharp* forgetting alarm needs real-timestamp data | Predictor head-to-head | ASSISTments (capped) vs Duolingo/Anki (real-ts) | Failure AvgPrec, precision@recall | Precision materially higher on real-ts | ⚠️ **REVISED — Duolingo also weak (2026-07-21):** real timestamps ≠ strong forgetting signal. On Duolingo, recall is ~flat vs gap (Spearman −0.02; warm≈cold recall), and a **difficulty prior (AUC 0.611) beats every forgetting model (0.53)** — fitting the memory model adds nothing (`duolingo_fit_eval_v6.csv`). Third dataset confirming: recall is driven by item difficulty + student ability, not elapsed time. Sharp forgetting alarm now rests **solely on Anki**, where the scheduler manufactures near-threshold reviews. This is *strong evidence for the thesis* (prediction=observational/difficulty vs scheduling=interventional/spacing are near-orthogonal). **✅ CONFIRMED on Anki (2026-07-21):** the fitted DSR/FSRS model **beats the difficulty prior 0.673 vs 0.607** (and beats off-the-shelf FSRS 0.647) on held-out recall — the *opposite* of Duolingo. Forgetting is a usable signal on Anki. `anki_fit_eval_v6.csv`. **Nuance (`anki_prediction_v6.csv`):** forgetting matters *via a stability model* — FSRS wins, but crude time-features in a logistic don't add held-out AUC (ΔAUC −0.013, temporal covariate shift over the chronological split). Yet the `log_delta_t` coefficient is −0.51 (**3× Duolingo's −0.18**), confirming real forgetting signal. Alarm is honestly *moderate*: calibrated (ECE 0.09), catches 55% of lapses at precision 0.28 (1.4× base), fail-AP 0.30 — comparable to ASSISTments in relative terms, not dramatically sharper. |

**Go/no-go gate:** E1. If the widened panel does not bring p<0.05, we re-scope
the framing (e.g. condition the claim on model family) before investing in E2–E7.
→ **PASSED (2026-07-21).** Panel widened 6→10 (added FSRS, SAKT, AKT, Leitner);
ρ went −0.771→−0.806, permutation p 0.07→0.0071. New attention predictors (AKT #2,
SAKT #3 on prediction) rank #8/#10 on scheduling — reinforcing, not diluting, the
anti-diagonal. Leitner (a box system) is the #2 scheduler while #9 predictor. The
v6 program is greenlit. Artifacts: `results/phase1_gate_panel_v6.csv`,
`results/phase1_gate_correlation_v6.csv`. Caveat: FSRS ran on default weights and
landed mid-pack; fit per-dataset in Phase 0 before the real-timestamp datasets.

**Decomposition finding (honest caveat — motivates Phase 1.5 / E2b).** The full-panel
ρ=−0.806 is carried largely by a *between-group* split, not a smooth trend:
deep-KT subset (DKT/DKVMN/SAKT/AKT) mean retention 0.222 vs native-scheduler subset
(SM-2/HLR/FSRS/Leitner/GMT/KARL) 0.557. Within the native subset ρ=−0.26 (p=0.62,
ns); within deep-KT n=4 (underpowered). Initial hypothesis was **time-blindness**
(the deep KT `retrievability()` ignores elapsed time), but **E2b/Phase 1.5 refuted
it**: a time-aware deep KT (DKT-Forget) predicts *better* yet schedules *worse*
than plain DKT. So elapsed-time sensitivity is not the fix. Working hypothesis now:
the **argmin-P greedy policy** is the deeper culprit (all deep models schedule
badly under it regardless of time-awareness), possibly because a sharper
failure-predictor over-concentrates reviews on the single most-likely-failure and
starves coverage. This is not yet pinned down — the mechanism is exactly what the
C1/E2 ablation must establish, and a fair test needs (a) a proper non-argmin
scheduling policy for deep models and/or (b) real-timestamp data where time
signal is strong (ASSISTments timestamps are synthetic). **Update — E2c ran (a):**
GMT's spacing factor over the deep models recovers +0.18 retention on average
(the proxy *was* partly unfair), but not enough to reach the top schedulers, and
the anti-correlation survives at ρ=−0.73 (p=0.014). So report the **fair-policy ρ
as the headline** and treat the naive argmin-P proxy as an ablation, not the
result. The scheduling axis
also remains simulation-only and uses the *v5* single SimulatedLearner (shares
memory physics with GMT-SRS); the independent simulator panel that removes this
circularity is **E6/Phase 4, not yet built** — do not read the gate as a
circularity-free scheduling win.

**★ Cross-dataset synthesis (2026-07-21) — a load-bearing finding.** Whether the
forgetting model beats a plain per-item difficulty prior at predicting recall:

| Dataset | Timestamps | Review pattern | Forgetting vs difficulty prior |
|---------|-----------|----------------|--------------------------------|
| ASSISTments | synthetic | tutoring, arbitrary spacing | ≈ tie, both weak (~0.62) |
| Duolingo | real | massed practice (68% <2.4h) | **prior wins** 0.61 vs 0.53 |
| Anki | real | scheduler-spaced to forgetting edge | **forgetting wins** 0.67 vs 0.61 |

The discriminator is **not** real-vs-synthetic timestamps — it is whether a
scheduler spaced the reviews near the forgetting threshold. **Forgetting only
becomes a usable predictive signal once scheduling has created it.**

**Breadth confirmation — EdNet (2026-07-21, 4th domain).** EdNet (TOEIC test-prep,
11.8M interactions, 93k users — language/exam domain) confirms the *who/what*
half: difficulty(+0.84)+ability(+0.38) dominate; temporal features add ΔAUC
**+0.002** (session-gap coef ≈ 0). EdNet is single-exposure (14% repeat) so it
tests who/what, not item-forgetting. Across 4 domains (math/vocab/exam) the who/what
dominance holds; the *forgetting* half remains Anki-only (SRS repeated review).
`ednet` (o11122/ednet-100k, open). This deepens
the thesis: observational recall prediction (what deep KT excels at) is dominated
by difficulty/ability and is near-blind to forgetting *unless* the data was
already well-scheduled — you need scheduling to *see* forgetting and forgetting to
*schedule*. Paper-worthy in its own right; frame as a headline supporting result.
Artifacts: `{memory,duolingo,anki}_fit_eval_v6.csv`.

---

## 4. Datasets (broad coverage, incl. Duolingo)

Selection priorities: (a) recognisable to KT/SRS reviewers, (b) real timestamps
where possible (the v5 Duolingo lesson: elapsed-time is the whole game), (c)
domain spread. Each port is real work, not a drop-in.

**Committed set: 6 datasets** (5 locked + engineering #6). **[Decision 4 ✓]**

| # | Dataset | Domain | Real timestamps | Role (claim) | Notes / risk |
|---|---------|--------|:---------------:|------|--------------|
| 1 | **ASSISTments 2009** | Math (K-12) | ✗ (ordinal, synth) | Legacy anchor, v5 comparability | Already processed |
| 2 | **EdNet (KT1)** | Language (TOEIC) | ✓ | Scale + real-ts prediction (E8) | Very large; subsample students |
| 3 | **Duolingo SLAM / HLR (2016)** | Language | ✓ | Transfer beyond math + sharp alarm (E8, E10) | **Port properly — see §4.1** |
| 4 | **Anki / MaiMemo revlog (FSRS)** | Language (vocab) | ✓ | **Native FSRS + real-log OPE (E7)** | Enables E7; priority real-ts set |
| 5 | **Eedi (NeurIPS 2020)** | Math (diagnostic) | partial | **Directed-structure recovery (E4)** | KC/topic tree required for E4 |
| 6 | **Engineering set** — PSLC DataShop *Statics* (primary) / CSEDM (fallback) | Engineering | ✓ (tutor logs) | Domain-spread claim (C4) | **Awkward port; real effort budgeted. If it can't be made clean, drop to a math+language claim rather than ship a weak result** |

**3 of 6 have real timestamps** (EdNet, Duolingo, Anki) — the ones that carry the
predictor + OPE claims. Every claim needing a specific dataset property is
covered: E4 → Eedi (graph), E7 → Anki (real logs), E8/E10 → Duolingo (real-ts
language), C4 → the engineering #6.

**Domain labels in the paper:** **math** (ASSISTments/Eedi), **language**
(Duolingo/Anki/EdNet-TOEIC), **engineering** (Statics/CSEDM #6). Engineering is
attempted, not assumed — if the port stays shallow we claim math+language and log
engineering as future work (honest-scoping discipline from v5).

**Priority order for Phase 3:** Anki first (unlocks E7), then Duolingo (§4.1),
then EdNet, Eedi, and the engineering #6 last (highest port risk).

### 4.1 Duolingo, done properly (fixing the v5 §16 failure)

The naive v5 port sat at chance because native HLR also collapsed → the *setup*
was wrong, not the data. The valid port needs all four fixes:

1. **Graded target.** Regress / weighted-binomial on `p_recall` (as in Settles &
   Meeder 2016), not a binarised 0/1 label at 0.5. Report the graded metric
   (MAE on p_recall / weighted logloss) alongside a thresholded AUC for
   cross-dataset comparability.
2. **Refit memory params to Duolingo's time scale.** The fitted DSR model (§5)
   makes this a per-dataset fit rather than a hand-tune — this is exactly why the
   memory-model swap is Phase 0.
3. **Explicit cold-start handling.** 33% of held-out rows are first encounters;
   define an unseen-item prior instead of R=0, and report cold-start vs.
   warm-start slices separately.
4. **Lexeme-similarity transfer source.** Replace the concept graph with a
   lexeme/lemma-sharing similarity (shared lemma, morphological family) so the
   transfer operator (E3/E8) has a meaningful graph on this dataset.

Duolingo is where the **predictor** and the **forgetting alarm** (E10) should
sharpen, and where **transfer generalises beyond math** (E8). It is a first-class
dataset in v6, not a scoping footnote.

---

## 5. Method panel (10–12)

| Method | Role | Predictor? | Scheduler? | Why included |
|--------|------|:---------:|:----------:|--------------|
| GMT-SRS (ours) | Proposed | ✓ | ✓ | The scheduler under test |
| SM-2 | Classical | ✓ | ✓ | Legacy anchor |
| HLR | Classical | ✓ | ✓ | Native to Duolingo |
| **FSRS** | Modern SRS | ✓ | ✓ | **Mandatory** — SOTA SRS; dual-role point on the E1 scatter |
| KARL | Retrieval | ✓ | ✓ | Existing |
| DKT | Deep KT | ✓ | (proxy) | Existing |
| DKVMN | Deep KT | ✓ | (proxy) | Best predictor / worst scheduler — the anti-correlation exemplar |
| **SAKT** | Deep KT (attn) | ✓ | (proxy) | Expected KT baseline |
| **AKT** | Deep KT (attn) | ✓ | (proxy) | Expected KT baseline; strong predictor |
| **+1–2 schedulers** | e.g. threshold/half-life-target, greedy-argmin-R variants | — | ✓ | More scheduling points to stabilise the E1 rank correlation |

Getting to ~12 points — and especially adding FSRS as a genuine *dual-role*
method — is what can move E1 to p<0.05 and makes the scatter legible.

---

## 6. The ML core: causal transfer operator + shortcut ablation (C1+C2)

### 6.0 The shared-backbone architecture (C3) — resolves Decisions 1 & 2

The fitted DSR (Decision 1) and the recurrent backbone (Decision 2) are one
design, not two: DSR is the interpretable physics sub-state; the recurrent/SSM
backbone is the rich representation that *contains the observational shortcuts*.

```
              ┌─────────────────────────────────────────┐
  interactions│  Shared backbone (compact recurrent/SSM) │
  ───────────▶│  → rich latent h_t  (ability, streaks,   │
              │     recency = SHORTCUTS)                  │
              │  → fitted DSR sub-state (D, S, R)         │  ← interpretable physics
              └──────────┬───────────────────┬───────────┘
                         │                   │
              ┌──────────▼─────────┐  ┌──────▼──────────────────────┐
              │ RECALL head        │  │ SCHEDULING head             │
              │ h_t + R → P(recall)│  │ DSR (S,D,R) + learned       │
              │ USES shortcuts →   │  │ transfer operator over GAT  │
              │ best prediction    │  │ NO shortcuts →              │
              │                    │  │ interventional value        │
              └────────────────────┘  └─────────────────────────────┘
```

The anti-correlation (E1) and mechanism (C1/E2) fall out of this by construction:
the recall head wins by exploiting shortcuts in `h`; the scheduling head cannot,
because those features do not change under the intervention (choosing to review).
A DSR-only backbone was rejected (Decision 2) as too low-dimensional to hold the
shortcuts C1 depends on.

**Build C1 and C2 together — they share the same identification machinery.**

**The estimand (C2).** For an ordered concept pair (i→j), the causal effect of
reviewing i on the recall of j at the next encounter, controlling for confounders
Z (student ability, curriculum position/order, item difficulty, elapsed time).
This is a directed, per-pair quantity — N×N — which is why it needs a
**GAT parameterisation** (low-rank, feature-driven) to be identifiable from a
weak signal at N≈101 concepts. The operator `T[i→j] = g_θ(GAT_i, GAT_j, edge
features)` replaces the hand-set `λ·max(0,cos)`.

**Identification strategy (shared by C1 and C2):**
- Confounder set Z: student latent ability (from the backbone), curriculum
  position, item difficulty, spacing/elapsed time.
- Approach: fit on **held-out recall** with Z as controls (regression /
  doubly-robust style); report both the operator's predictive lift (E3) and its
  recovery of directed prerequisite structure (E4).
- The **shortcut ablation (C1)** reuses Z: remove ability/streak/difficulty
  features from the best predictor and measure ΔAUC (prediction) vs. Δretention
  (scheduling). The claim is that shortcuts are *observational* — predictive but
  non-actionable — so their removal hurts prediction but not scheduling.

**Overfitting guard.** N×N directed effects will overfit a weak signal without
the GAT low-rank prior. Validate with: held-out CI (E3), structure recovery (E4),
and an ablation of the parameterisation (full N×N vs GAT-regularised) to show the
regulariser is load-bearing.

---

## 7. Scheduling-eval credibility (E6, E7 — the ML reviewer's #1 attack)

Simulation alone will not carry a scheduling superiority claim at an ML venue.

- **E6 — Independent simulator family.** Build ≥1 simulator whose generative
  process is *architecturally different* from GMT-SRS's memory model (candidate:
  a BKT/IRT-based or a learned deep-KT simulator). "Different family agrees" is
  far stronger than "different seeds of the same family" (the v5 robustness grid).
- **E7 — Off-policy / counterfactual eval on real logs.** On Anki/MaiMemo, real
  review *decisions* and *outcomes* both exist. **Method: model-based OPE
  [Decision 3 ✓]** — importance-sampling is infeasible here because the logging
  policy (FSRS/SM-2 picking due cards) is near-deterministic, so propensities
  degenerate and IPS variance blows up. Instead: **fit the DSR forgetting model
  to the real revlogs, then estimate retention under GMT-SRS-chosen intervals vs.
  FSRS/SM-2-chosen intervals using that fitted-to-real-outcomes model as the
  outcome function.** More defensible than the hand-built simulator because the
  outcome model is fit to the *target domain's real recall*. Add a doubly-robust
  correction if any stochastic exploration exists in the logs. This is the
  highest-risk item and the biggest credibility unlock; scope it during Phase 3
  and treat a *reported estimate with honest CIs* as success — not necessarily a
  win.

---

## 8. Phased build plan with gates

**Reordered 2026-07-21** after the Phase-0 finding: ASSISTments' synthetic
timestamps block every time-related claim, so real-timestamp data is pulled
*forward* (ahead of the ML core). Duolingo (already local) first, then Anki.

| Phase | Work | Status / gate |
|-------|------|---------------|
| **1 — Panel + gate** | Add FSRS, SAKT, AKT, Leitner → recompute E1 ρ, p | ✅ **DONE** — ρ=−0.806, perm p=0.007, n=10 |
| **1.5 — Time-aware control** | Add time-aware DKT-Forget, rerun panel (E2b) | ✅ **DONE** — predicts better, schedules worse; time-blindness refuted; ρ robust |
| **1.6 — Fair-policy control** | Give deep models GMT's spacing over their R̂ (E2c) | ✅ **DONE** — +0.18 lift but anti-correlation survives (ρ=−0.73, p=0.014); fair-policy ρ is the headline |
| **0 — Memory-model fit** | Make DSR / v5 model fittable per-dataset; validate on ASSISTments | ✅ **DONE, negative** — no forgetting-curve fit beats the v5 default on ASSISTments (synthetic timestamps); keep v5 default here, machinery retained for real-ts data. **Motivated the reorder below.** Leakage refit (GAT/SimLearner train-only) deferred, folded into per-dataset builds |
| **2 — Duolingo (real-ts prediction)** | Fit DSR on real timestamps; transfer (E8); time-awareness | ✅ **DONE, negative but clarifying** — weak forgetting signal (massed practice); difficulty prior beats forgetting 0.61 vs 0.53; transfer null (ΔAUC −0.0001). Recall driven by ability(+6.0)+difficulty(+4.7)≫forgetting(−0.18). Fed the cross-dataset synthesis. |
| **2b — Independent simulator panel (E6)** | Build fake-student simulators from a *different* generative family (BKT/IRT and/or a trained deep-KT model) — **no new data needed**; re-run the scheduling comparison and the anti-correlation under each. **Partial** circularity fix (still simulation, but no home-field bias). Can run in parallel | GMT-SRS win + anti-correlation hold under ≥2 independent simulator families; if they disagree, catch it now |
| **3 — Anki (real-ts scheduling / OPE)** ⭐IN PROGRESS | Open dataset `fsrs-dataset` (71 users, no auth; gated 10k needs HF login). ✅ **DSR fit DONE** — forgetting beats prior 0.673 vs 0.607, fitted beats default. **Next: E7** model-based off-policy eval of scheduling on real review logs (`fit_anki.py` → OPE); time-awareness + alarm (E2b/E10 redo on real forgetting) | E7 estimate + CI reported — the definitive real-log scheduling test |
| **4 — ML core** | Shared-backbone two-head architecture (C3); learned causal transfer operator (C2/E3/E4); shortcut/mechanism ablation (C1/E2), now grounded in real-ts data + the over-concentration finding | E3 CI excludes 0 & beats v5 effect; C1 pins the mechanism |
| **5 — Breadth** | Remaining datasets for cross-domain generalisation: EdNet, Eedi (graph→E4), engineering #6 (Statics/CSEDM) | Core claims reproduce on ≥5 datasets, ≥2 domains |
| **6 — Write-up** | Figures/tables (§9), draft, honest-scoping pass | Every §3 claim has a named result file |

**Priority tension to decide later (flagged now):** for an ML venue, E7 (real-log
OPE) matters more than datasets #6–8. If time is short, cap datasets at 3–4 real
ones and spend the surplus on E7 rather than breadth.

---

## 9. Figures & tables (target set)

- **F1 — The anti-correlation scatter.** Harness AUC vs scheduling retention,
  10–12 methods, FSRS highlighted as a dual-role point. ρ + p in caption. *(E1)*
- **F2 — Mechanism.** Shortcut-ablation: prediction AUC ↓ vs scheduling retention
  flat/↑ as observational features are removed. *(E2, C1)*
- **F3 — Learned operator.** (a) predictive lift vs cosine/random/co-occ with CIs;
  (b) directed-structure recovery vs curated DAG. *(E3, E4, C2)*
- **F4 — Cross-dataset generalisation.** E1/E3 effect per dataset (math vs
  language vs engineering), with real-ts vs synthetic-ts split. *(C4)*
- **F5 — Scheduling credibility.** Retention under independent simulator families
  + the real-log OPE estimate. *(E6, E7)*
- **F6 — Calibration & alarm.** ECE and failure-AvgPrec, ASSISTments (capped) vs
  Duolingo/Anki (real-ts) side by side. *(E9, E10)*
- Tables: full method panel × (prediction, scheduling) metrics; per-dataset
  significance; operator ablation.

---

## 10. Risks & mitigations

| Risk | Likelihood | Mitigation |
|------|:----------:|-----------|
| E1 stays p>0.05 even at n=12 | Med | Phase-1 gate catches it early; fallback: condition claim on model family / report as effect-size with CI, not just p |
| Learned operator overfits weak signal (N×N) | High | GAT low-rank prior; held-out CI + structure recovery + parameterisation ablation as guards |
| OPE (E7) inconclusive on real logs | High | Frame as "reported estimate with CIs," not a required win; simulator-family agreement (E6) as the primary scheduling evidence |
| Duolingo re-port fails again | Med | The four §4.1 fixes address each diagnosed v5 cause; DSR per-dataset fit removes the saturation cause |
| No clean engineering dataset | High | Report math+language solidly; mark engineering best-effort; don't gate on it |
| Scope (8 datasets) crowds out E7 | Med | Explicit cap-at-4 fallback; E7 > datasets #6–8 for an ML venue |
| Reviewer: greedy 1-step scheduling | Low | Name it, defend it; cite lookahead as scoped future work |

---

## 11. Decisions (resolved)

1. **Memory model** — ⚠️ **REVISED (2026-07-21).** Original plan was a full swap to
   fitted FSRS-DSR. **Phase-0 evidence overturned it:** on ASSISTments, off-the-shelf
   FSRS fits *worse* (held-out AUC 0.557) and even fitting the v5 model's own params
   does **not** beat the v5 hand-tuned default (0.623 vs 0.627) — because ASSISTments
   correctness is difficulty-driven and its timestamps are synthetic, so no
   forgetting-curve model has a real time signal to fit (train BCE stuck ~1.9–2.0).
   **Resolution:** keep the v5 default MemoryModel on ASSISTments; the
   *fitting machinery* (`fit_memory_model.py`, `fit_dsr.py`) is correct and retained,
   but its portability payoff can only be shown on **real-timestamp data (Anki /
   Duolingo)** where forgetting is a strong signal. FSRS becomes the native backbone
   there, not on ASSISTments. Artifacts: `results/{dsr,memory}_fit_eval_v6.csv`.
   → drove the decision to pull Anki forward (Phase 3 before Phase 2).
2. **Backbone for C3** — ✅ **Compact recurrent / SSM** (not AKT-class attention,
   not DSR-only). DSR is the interpretable sub-state; the recurrent state holds
   the shortcuts C1 ablates. AKT/SAKT stay pure baselines. → §6.0.
3. **OPE method for E7** — ✅ **Model-based OPE** (fit DSR to real revlogs, roll
   out policies), because the near-deterministic logging policy breaks IPS.
   Doubly-robust correction if stochastic exploration is present. → §7.
4. **Dataset count** — ✅ **6 committed** (ASSISTments 2009, EdNet, Duolingo,
   Anki/MaiMemo, Eedi, + engineering #6 = Statics/CSEDM). Engineering attempted,
   dropped honestly if the port stays shallow. → §4.

**Remaining sub-choices (defer to build time, not blocking):** exact
recurrent/SSM cell (GRU vs lightweight SSM); low-rank dimension for the GAT
operator; graded-target loss form for Duolingo (regression vs weighted-binomial).

---

## 12. Mapping to your five original proposals

| Your proposal | Where it lives here |
|---------------|---------------------|
| 6–7 more real datasets (math/lang/eng) | §4 (capped realistically; Duolingo + Anki first-class) — C4 |
| Independent fake-student panel | §7 E6 (upgraded to *different simulator family*) |
| Widen method panel 6→10–12 (FSRS/SAKT/AKT) | §5, Phase 1 — the E1 significance gate |
| Ablate shortcut features (explain anti-corr.) | §6 C1 / E2 — the paper's intellectual core |
| Learn the transfer operator (GAT parameterises) | §6 C2 / E3 / E4 — the ML novelty |
| (Bonus) re-evaluate predictor/scheduler architecture | §2 + C3 (shared backbone, two heads; fitted DSR memory model) |
