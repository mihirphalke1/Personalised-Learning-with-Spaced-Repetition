# Prediction ≠ Scheduling: Why Better Knowledge-Tracing Models Make Worse Spaced-Repetition Schedulers

*Draft v1 — abstract, introduction, results, and the evidence/methodology spine.
Citations verified via web search this session are marked ✓; canonical references
still to double-check before submission are marked (cf.).*

---

## Abstract

Knowledge tracing (KT) — predicting whether a learner will correctly recall an
item — is a large and active machine-learning subfield, and its progress is
measured almost entirely by the accuracy (AUC) of next-answer prediction on
standardized benchmarks [Piech et al. 2015 ✓; Ghosh et al. 2020 ✓; Liu et al.
2022 ✓]. This predictive accuracy is, in turn, increasingly proposed as the engine
for adaptive instruction and review scheduling [Piech et al. 2015 ✓; Shu et al.
2024 ✓; Su et al. 2023 ✓]. We show this equivalence does not hold. Across a
pre-registered panel of ten recall-estimating methods — classical spaced-
repetition schedulers (SM-2, Leitner, HLR, FSRS) and deep KT models (DKT, DKVMN,
SAKT, AKT) — recall-prediction accuracy **anti-correlates** with scheduling
quality: Spearman ρ between −0.81 and −0.93 (permutation p ≤ 7×10⁻³) under **three
structurally independent simulator families** (a continuous stability/difficulty
model, Bayesian Knowledge Tracing, and ACT-R base-level activation), none of which
shares the schedulers' own assumptions. The *direction* of this effect replicates
on 298k real Anki reviews with no simulator: a strong but time-blind recall
predictor (held-out AUC 0.645) has exactly zero de-confounded scheduling value. We
explain the effect mechanistically: a standardized decomposition across four
datasets shows recall is dominated by *who* (learner ability) and *what* (item
difficulty), while the *when* (forgetting-over-time) signal that scheduling needs
is small in observational data and grows only once a scheduler has spaced reviews
near the forgetting threshold. Finally, we report an honest negative ledger: a
graph-memory scheduler of our own and a learned transfer operator both fail their
tests, closing the "just train a better model" escape. Our contribution is an
analysis, not an algorithm: the field's leaderboard number is only weakly — and
often inversely — related to the quantity adaptive scheduling actually requires.

---

## 1. Introduction

Spaced repetition is one of the most robust findings in the science of learning
and underpins software used by hundreds of millions of people, from Duolingo's
vocabulary review [Settles & Meeder 2016 ✓] to the Anki flashcard ecosystem's
FSRS scheduler [Su et al. 2023 ✓]. In parallel, **knowledge tracing** has become a
major machine-learning subfield: deep sequence models that estimate a learner's
latent knowledge and predict their next answer [Piech et al. 2015 ✓; Zhang et al.
2017 (cf.); Pandey & Karypis 2019 (cf.); Ghosh et al. 2020 ✓].

**The assumption we test.** Both communities are organized around one quantity —
the probability that a learner will recall an item — and around one tacit
assumption: that estimating this probability *more accurately* yields *better*
review scheduling. This assumption is not a strawman; it is built into how the
field measures progress and into deployed systems:

- **The KT scoreboard is prediction accuracy.** The standard benchmark, pyKT,
  ranks ten popular deep KT models purely by next-answer AUC/accuracy over seven
  datasets [Liu et al. 2022 ✓]; every model paper we cite reports AUC as its
  headline [Piech et al. 2015 ✓; Ghosh et al. 2020 ✓].
- **That accuracy is explicitly proposed as the engine for scheduling/
  sequencing.** The foundational DKT paper itself demonstrates using the trained
  predictor to *select the next exercise* / improve curricula [Piech et al. 2015
  ✓]. KARL states the pipeline plainly — "flashcard schedulers rely on student
  models to predict what students know … to select which cards to show next" —
  and, having improved recall-prediction AUC and calibration, deploys the model to
  schedule [Shu et al. 2024 ✓]. MaiMemo's production scheduler "alternates memory
  prediction and schedule optimization" [Su et al. 2023 ✓]. Duolingo's scheduler
  *is* a recall-probability (half-life) model [Settles & Meeder 2016 ✓], as is the
  optimal-control formulation of Tabibian et al. [PNAS 2019 ✓].

So the equivalence "better recall prediction ⇒ better scheduling" is the operating
principle of top-venue benchmarks and of systems with enormous user bases. If it
fails, a great deal of effort optimizes a number only loosely coupled to the
outcome it is meant to serve — a concern the field has already brushed against:
pyKT reports that the improvement of many deep KT models over the *first* deep KT
model is minimal, and that common evaluation errors inflate AUC [Liu et al. 2022
✓].

**What we find.** The equivalence breaks, and not weakly. Ranking ten recall-
estimating methods on two axes — prediction accuracy (held-out AUC on real data)
and scheduling quality (retention) — yields a strong *negative* correlation: the
best predictors are the worst schedulers. The effect is not a simulator artifact
(it holds across three independent memory theories) and is not merely simulated
(its direction is confirmed on real logs).

**Why it happens.** Recall prediction and scheduling need different information.
Prediction is dominated by *who* and *what* — stable properties a powerful model
learns easily and a time-blind model can exploit fully. Scheduling needs *when* —
the forgetting trajectory of a specific item — which is nearly invisible in
observational data and which the highest-accuracy models can safely ignore. A
predictor optimized for AUC therefore becomes structurally blind to the one signal
scheduling depends on, and when used to schedule it over-drills already-known
items while letting near-threshold items lapse.

**Contributions.**
1. **A theory of the decoupling** (§2A; full detail in `PAPER_THEORY_v1.md`): recall
   splits into a time-invariant *level* (who/what) that prediction rewards and a
   *forgetting slope* (when) that scheduling needs; the AUC objective barely rewards
   the slope, observational data attenuates it, and its magnitude is not identifiable
   from competent-scheduler logs — so the anti-correlation is structural, and it is
   confirmed on a known-slope synthetic frontier and a real-data double dissociation.
2. **The anti-correlation** (§3.1): ρ = −0.81 / −0.93 / −0.93 across three
   independent simulator families, surviving fair-policy and time-aware controls.
3. **A mechanistic account** (§3.2): a standardized who/what/when decomposition on
   four datasets showing prediction is a who/what problem.
4. **The forgetting gradient** (§3.3): forgetting becomes predictively usable only
   where a scheduler has created it — a real-data confirmation on Anki with no
   simulator (§3.4).
5. **Two adoptable artifacts** (§4; full detail in `PAPER_CONTRIBUTIONS_v1.md`): a
   de-confounded **scheduling-competence (SC)** metric (held-out AUC lift beyond
   card state; a time-blind predictor scores zero) and a **scheduler-centric
   evaluation protocol (SCEP)**, plus **an honest negative ledger** (§3.5) that
   rules out the "build a better model" rebuttal.

The value is a correction to a field-wide assumption grounded in theory, a metric
and protocol for scheduler-centric, circularity-controlled evaluation, and the
evidence that the effect is structural rather than a modelling deficiency.

---

## 2. Setup (condensed — full protocol in Methods)

**Two axes.** *Prediction*: held-out recall AUC on real interaction logs, with
leakage-safe streaming (past-only) features and per-learner chronological 80/20
splits. *Scheduling*: final retention when the method drives review selection for
a simulated learner over an episode, plus a real-log competence metric (§3.4).

**The pre-registered 10-method panel.** Classical/algorithmic: SM-2 [Woźniak
1990, cf.], Leitner [1972, cf.], HLR [Settles & Meeder 2016 ✓], FSRS/DSR [Su et
al. 2023 ✓], KARL [Shu et al. 2024 ✓]. Deep KT: DKT [Piech et al. 2015 ✓], DKVMN
[Zhang et al. 2017, cf.], SAKT [Pandey & Karypis 2019, cf.], AKT [Ghosh et al.
2020 ✓]. Plus our proposed GMT-SRS (see §3.5).

**Datasets.** ASSISTments (skill-tagged math), Duolingo (2.24M reviews, real
timestamps) [Settles & Meeder 2016 ✓], Anki (real timestamps, scheduler-spaced
flashcards), EdNet (11.8M interactions, breadth).

**Three independent simulator families** (to break circularity — a scheduler
evaluated in a world that shares its own memory assumptions "grades its own
homework"):
- **F1 — Stability/Difficulty:** continuous S/D, single-trace exponential
  forgetting (shares physics with memory-model schedulers).
- **F2 — BKT:** discrete latent knowledge, slip/guess emission, geometric per-day
  decay [Corbett & Anderson 1994, cf.].
- **F3 — ACT-R:** multi-trace base-level activation, power-law decay, logistic
  read-out; reproduces the spacing effect endogenously [Anderson & Schooler 1991,
  cf.]. Distinct from every scheduler's belief, including FSRS's single-stability
  power law.

---

## 2A. Why prediction and scheduling decouple (theory)

*Condensed; full statements and proof sketches in `PAPER_THEORY_v1.md`.*

We adopt the recall model our schedulers already assume: for gap `t`,
`logit p(t) = m − c·g(t)`, where the **level** `m = ability − difficulty` is
time-invariant (who/what), `g` is a monotone forgetting kernel, and the per-item
**slope** `c` is the forgetting rate (when). Prediction is a question about the
level; scheduling is a question about the slope.

This is a **predict-then-optimize / decision-focused-learning** problem [Elmachtoub
& Grigas 2022; Donti et al. 2017; Wilder et al. 2019; Mandi et al. 2024]: the
training loss (recall AUC) and the decision loss (scheduling regret) differ, and we
make the gap precise for spaced repetition.

- **Prop 1 (prediction = level).** When the level varies far more than the
  forgetting term (which §3.2 shows), an AUC-optimal predictor can set its slope
  estimate to zero at negligible AUC cost. The objective barely rewards the slope.
- **Prop 2 (observational attenuation).** Under a competent logging policy (long
  gaps to strong cards), the slope estimated from observed recall is biased toward
  zero and can flip sign, which is the flat Anki curve of §3.4, negative only after
  de-confounding.
- **Prop 3 (regret identity, provable).** With the level known, scheduling regret is
  governed by the ratio of true to believed slope, a quantity AUC does not
  constrain, so the AUC-optimal and regret-optimal predictors need not coincide. The
  *negative* slope of the relationship (the anti-correlation) is an auxiliary
  mechanism we **illustrate** on synthetic ground truth, not a theorem.
- **Prop 4 (non-identifiability, exact).** Assuming an unrestricted level, under a
  deterministic logging policy where the interval is a function of card state the
  slope is not identified: any `c′` is absorbed by redefining `m′(s) = m(s) −
  (c − c′)·g(t)`, leaving the likelihood unchanged. (A restricted level identifies
  `c` only by fragile functional form, which we do not invoke.) So magnitude needs
  interventional variation or a known-slope simulator (§3.4), while direction is
  estimable only where a scheduler injected spacing (§3.3). *Corollary:* real,
  near-deterministic logging (Anki's jitter, `Var(g|s)=ε>0`) identifies `c` only
  weakly, with a variance-`O(1/ε)` estimate — which is exactly why SC is a floor on
  scheduling value, not a measurement. This is the paper's load-bearing formal result.

**Confirmation.** On synthetic data with a *known* slope, the AUC-optimal predictor
uses a slope ≈1/5 of the truth and schedules far worse than the slope-correct oracle
(gap +0.28–0.37; ρ = −1.0 along the tradeoff, all seeds; `run_theory_frontier.py`).
On real data, removing who/what craters prediction (−0.09…−0.26) while removing
forgetting does not, and a strong time-blind predictor (DifficultyPrior, AUC 0.645)
has zero de-confounded scheduling competence (`run_shortcut_ablation.py`, §3.4).
These are stylized first-order results, meant as a foundation that predicts the
empirical findings rather than a general impossibility proof.

---

## 3. Results

### 3.1 Recall-prediction accuracy anti-correlates with scheduling quality
**(Figure 1, three panels)**

Ranking the ten methods by prediction AUC (x) against scheduling retention (y):

| Simulator family | Physics | Spearman ρ | perm. p |
|---|---|---:|---:|
| F1 — Stability/Difficulty | single-trace exponential | **−0.806** | 0.007 |
| F2 — BKT | discrete knowledge + geometric decay | **−0.927** | 0.0003 |
| F3 — ACT-R | multi-trace power-law activation | **−0.927** | 0.0003 |

The best predictors — DKVMN (AUC 0.719), AKT (0.714), SAKT (0.672) — are the
worst schedulers; the weakest predictors — KARL (0.526), Leitner (0.579), SM-2
(0.582) — are the best schedulers. The relationship holds at ρ ≈ −0.93 across
three structurally different physics of memory, none of which is any scheduler's
own belief, so it is not an artifact of belief=world. In the ACT-R world the
mechanism is visible in the traces: the deep models keep the learner answering
correctly *in session* (0.85–0.92) by re-showing known items, but final retention
collapses (0.36–0.55) because near-threshold items are neglected.

**Controls.**
- *Time-aware (E2b):* a time-aware deep KT (DKT-Forget) predicts *better* than DKT
  yet schedules *worse* — time-blindness alone is not the cause; adding a clock to
  a KT model does not rescue scheduling.
- *Fair-policy (E2c):* giving every deep model the same spacing mechanism lifts
  their retention (+0.18 on average — the naive argmin-probability proxy did
  handicap them), but the anti-correlation survives at ρ = −0.73 (p = 0.014). This
  is the conservative headline.

### 3.2 Prediction is a *who/what* problem, not a *when* problem
**(Figure 2)**

An identical standardized logistic decomposition on the three item-repeat datasets
(leakage-safe features, per-user chronological split):

| Dataset | item difficulty (what) | learner ability (who) | forgetting/gap (when) |
|---|---:|---:|---:|
| ASSISTments | 0.42 | 0.64 | −0.02 |
| Duolingo | 0.29 | 0.50 | −0.05 |
| Anki | 1.36 | 0.08 | −0.37 |

Difficulty and ability dominate everywhere; the forgetting coefficient is small
but **grows ~18× across the gradient** (−0.02 → −0.37), largest exactly where the
scheduler has placed reviews near the forgetting threshold (Anki). EdNet (11.8M
interactions) confirms the who/what half on a fourth domain. The signal deep KT
excels at is orthogonal to what scheduling needs.

### 3.3 Forgetting is usable for prediction only where a scheduler created it
**(Figure 3)**

Does a forgetting model beat a plain difficulty prior at predicting held-out
recall?

| Dataset | review pattern | forgetting model | difficulty prior | winner |
|---|---|---:|---:|---|
| ASSISTments | arbitrary (synthetic ts) | 0.627 | 0.626 | ≈ tie |
| Duolingo | massed (68% < 2.4 h apart) | 0.537 | 0.626 | **prior** |
| Anki | scheduler-spaced | **0.673** | 0.613 | **forgetting** |

The discriminator is not real-vs-synthetic timestamps — it is whether reviews were
spaced near threshold. You need scheduling to *see* forgetting and forgetting to
*schedule*: observational recall prediction is near-blind to what scheduling needs.

### 3.4 The direction holds on real logs, with no simulator

The standing objection to §3.1 is that scheduling quality is measured in
simulation. On 298k real Anki reviews we confirm the *direction* directly. The raw
recall-vs-interval curve is nearly flat (0.872 at <1 day → 0.841 at 90+ days)
**only because** the scheduler gave long intervals to strong cards (mean past-
recall 0.53 → 0.91 across those buckets) — a clean demonstration that scheduling
quality cannot be read off logs naively. Using method-agnostic, history-only card-
state features, we residualize outcome and interval on state (Frisch–Waugh–Lovell);
the residual forgetting slope is negative (corr = −0.085 — the curve the selection
bias hid). Each method's **scheduling competence** is the held-out AUC lift its
prediction adds beyond card-state. A deliberately time-blind but strong predictor
(DifficultyPrior, AUC **0.645**, the 2nd-best predictor) yields **exactly zero**
competence — a strong recall predictor that contributes nothing to scheduling, on
100% real outcomes. Time-aware methods separate cleanly and positively (fitted
FSRS highest). The magnitudes are small because a competent scheduler flattens the
forgetting signal in its own logs — an identifiability limit that is itself why the
*magnitude* of scheduling gaps still needs simulation, even though the *direction*
does not.

### 3.5 What does not work (honest ledger)

- **A proposed graph-memory scheduler (GMT-SRS)** wins only in the simulator that
  shares its physics (F1); it ranks 5/10 (BKT) and 6/10 (ACT-R) in the independent
  worlds, losing to SM-2, Leitner, FSRS, KARL, and HLR. We retract its apparent
  advantage — it is a data point, not a system.
- **A learned transfer operator** (our intended ML contribution) carries almost no
  signal (+0.007 AUC on ASSISTments; null on Duolingo).
- **Fitting the forgetting model** helps only on scheduler-spaced Anki, not on
  synthetic or massed data.

These negatives close the obvious rebuttal ("just build a better model"): the
anti-correlation is structural, not a modelling deficiency. The information
scheduling needs is not in the data that prediction models feast on.

---

## 4. Why this problem exists — and what we propose

**Why it exists (the assumption is real and load-bearing).** The field measures KT
by next-answer AUC [Liu et al. 2022 ✓; Piech et al. 2015 ✓; Ghosh et al. 2020 ✓],
and both the literature and deployed systems treat that accuracy as the substrate
for scheduling [Piech et al. 2015 ✓; Shu et al. 2024 ✓; Su et al. 2023 ✓; Settles
& Meeder 2016 ✓; Tabibian et al. 2019 ✓]. The crucial nuance: HLR and FSRS
schedule *well* precisely because they predict recall **as a function of elapsed
time** — they are forgetting models. The danger is importing the *deep-KT* notion
of prediction — time-agnostic next-answer AUC — as the scheduling engine. Our
DKT-Forget control shows even bolting time onto a deep KT does not fix it.

**What steps we took to ensure the effect is real** (not an artifact):
1. **Pre-registered panel** of 10 methods spanning 50 years of methodology.
2. **Three independent simulator families** with different memory physics, to rule
   out simulator circularity (the failure mode that inflated our own GMT-SRS).
3. **Fair-policy control** — equip every deep model with the spacing mechanism, so
   the result is not an artifact of a naive argmin-probability scheduling rule.
4. **Time-aware control** (DKT-Forget) — isolate time-blindness as a factor.
5. **Real-log confirmation** on Anki with a de-confounded, simulator-free metric.
6. **Multi-dataset mechanism** (4 domains) to explain, not just observe, the
   effect.
7. **Honest negative ledger** — we report our own failed method rather than
   overfitting a story.

**What we propose.**
- **Evaluate schedulers on scheduling.** Prediction AUC should not be reported as
  evidence of scheduling utility; the two must be measured separately.
- **Use independent-simulator panels** (≥ 2 memory theories that differ from the
  scheduler's belief) to avoid the circularity that makes any scheduler look good
  in its own world.
- **Treat time-awareness as first-class.** The usable scheduling signal is the
  forgetting trajectory; models and benchmarks that ignore elapsed time are
  optimizing the wrong quantity for this task.
- **Report the identifiability limit.** Because good scheduling erases its own
  footprint in the logs, real-log evaluation can validate *direction* but not
  *magnitude*; magnitude needs carefully de-circularized simulation.

---

## References (verified this session unless marked "cf.")

1. Piech, Bassen, Huang, Ganguli, Sahami, Guibas, Sohl-Dickstein. **Deep Knowledge
   Tracing.** NeurIPS 2015. arXiv:1506.05908. ✓
2. Ghosh, Heffernan, Lan. **Context-Aware Attentive Knowledge Tracing (AKT).** KDD
   2020. arXiv:2007.12324. ✓
3. Liu, Liu, Chen, Huang, Tang, Luo. **pyKT: A Python Library to Benchmark Deep
   Learning based Knowledge Tracing Models.** NeurIPS 2022 (Datasets &
   Benchmarks). arXiv:2206.11460. ✓
4. Settles, Meeder. **A Trainable Spaced Repetition Model for Language Learning
   (Half-Life Regression).** ACL 2016, pp. 1848–1858. ✓
5. Su, Ye, Nie, Cao, Chen. **Optimizing Spaced Repetition Schedule by Capturing
   the Dynamics of Memory (SSP-MMC-Plus, the DSR/FSRS basis).** IEEE TKDE 2023,
   DOI 10.1109/TKDE.2023.3251721. (See also Ye et al., KDD 2022, "A Stochastic
   Shortest Path Algorithm for Optimizing Spaced Repetition Scheduling.") ✓
6. Shu, Balepur, Feng, Boyd-Graber. **KARL: Knowledge-Aware Retrieval and
   Representations aid Retention and Learning in Students.** EMNLP 2024.
   arXiv:2402.12291. ✓
7. Tabibian, Upadhyay, De, Zarezade, Schölkopf, Gomez-Rodriguez. **Enhancing human
   learning via spaced repetition optimization.** PNAS 2019, 116(10):3988–3993,
   DOI 10.1073/pnas.1815156116. ✓
8. Zhang, Shi, King, Yeung. **Dynamic Key-Value Memory Networks for Knowledge
   Tracing (DKVMN).** WWW 2017. (cf.)
9. Pandey, Karypis. **A Self-Attentive model for Knowledge Tracing (SAKT).** EDM
   2019. (cf.)
10. Corbett, Anderson. **Knowledge Tracing: Modeling the Acquisition of Procedural
    Knowledge (BKT).** User Modeling and User-Adapted Interaction, 1994. (cf.)
11. Anderson, Schooler. **Reflections of the Environment in Memory (ACT-R
    base-level activation).** Psychological Science, 1991. (cf.)
12. Woźniak. **SuperMemo / SM-2 algorithm,** 1990. (cf.)  ·  Leitner, **So lernt
    man lernen,** 1972. (cf.)

*Also to add before submission (cf.): a KT survey (e.g., Abdelrahman, Wang & Nunes,
ACM Computing Surveys 2023) and SAINT/SAINT+ (Choi et al., L@S 2020; Shin et al.
2021) as further evidence of the AUC-leaderboard norm on EdNet.*
