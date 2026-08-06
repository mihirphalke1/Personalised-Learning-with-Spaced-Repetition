# Related Work (draft v1 — critical, gap-identifying rewrite)

*Replaces the one-to-two-sentence citations currently threaded through the
introduction (reviewer observation 4). Organized by theme; each theme states what
the line of work optimizes, what it establishes, and where it falls short for the
question we ask. Citation tags follow the draft convention: ✓ verified this
session, (cf.) canonical, to re-verify. Full details in `CLAIMS_AND_SOURCES.md`.*

The literature relevant to this paper divides into two large, largely separate
communities — knowledge tracing (KT) and spaced-repetition scheduling (SRS) — plus
a thin seam of work that connects them, a smaller literature on KT *evaluation*,
and an even smaller one on *causal / off-policy* evaluation in education. We take
each in turn and argue that, despite fifty years of combined effort, none of these
lines isolates or tests the assumption our paper attacks: that a more accurate
recall predictor is a better review scheduler.

## 2.1 Knowledge tracing and the AUC-leaderboard culture

Modern KT is a deep-sequence-modeling enterprise whose progress is measured, almost
without exception, by the AUC of *next-answer prediction*. Deep Knowledge Tracing
[Piech et al. 2015 ✓] recast the classical latent-skill problem as an RNN over
interaction sequences; a decade of architectural refinement followed — memory
networks (DKVMN [Zhang et al. 2017, cf.]), self-attention (SAKT [Pandey & Karypis
2019, cf.]), context-aware attention with explicit forgetting decay (AKT [Ghosh et
al. 2020 ✓]), and full Transformers (SAINT/SAINT+ [Choi et al. 2020; Shin et al.
2021, cf.]). The framing survey [Abdelrahman, Wang & Nunes 2023 ✓] confirms AUC as
the field's organizing metric.

*Critical read.* Three limitations matter for us. First, the benchmark quantity is
a **time-agnostic level prediction**: "will this learner answer this item correctly
next," not "how will recall of this item decay over the next month." Even models
that name forgetting (AKT's decay kernel) are still selected by next-answer AUC, so
the forgetting component is tuned only insofar as it helps that metric — which, as
our Prop 1 shows, is barely. Second, the gains are contested: the pyKT benchmark
[Liu et al. 2022 ✓] finds that many deep KT models improve only marginally over the
original DKT once evaluation leakage is removed, and that common protocol errors
inflate AUC. Third — and most important for this paper — *none of these works
evaluates the models as schedulers*. They establish predictive accuracy and stop,
leaving the leap to scheduling utility to the reader. Our contribution is precisely
to test that leap, and to show it fails.

## 2.2 Spaced-repetition scheduling and memory models

The SRS lineage is older and explicitly temporal. Heuristic schedulers — the
Leitner box system [Leitner 1972, cf.] and SM-2/SuperMemo [Woźniak & Gorzelańczyk
1994 ✓] — grow inter-review intervals with successful recalls. Learned memory
models replace the heuristic with a fitted forgetting curve: Half-Life Regression
powers Duolingo's scheduler by predicting recall *as a function of elapsed time*
[Settles & Meeder 2016 ✓]; DSR/FSRS (the SSP-MMC line) fits difficulty, stability,
and retrievability and now underlies the open-source Anki scheduler [Su et al. 2023
✓]. On the theory side, Tabibian et al. [PNAS 2019 ✓] derive an optimal-control
review policy from a memory model, and the cognitive-science models we borrow as
*simulators* — BKT [Corbett & Anderson 1994, cf.] and ACT-R base-level activation
[Anderson & Schooler 1991 ✓] — supply independent generative accounts of recall.

*Critical read.* The crucial and under-appreciated point is *why* these methods
schedule well: they are forgetting models whose predictions are **derivatives with
respect to time**. They succeed not because they predict next-answer accuracy well
— SM-2, Leitner, and KARL are the three *weakest* predictors in our panel yet three
of the best schedulers — but because they estimate the *slope* of the forgetting
curve, which is the quantity a threshold scheduler acts on. This community, however, evaluates on
*its own* metric family — simulated or logged retention under the model's own
memory assumptions — which makes cross-method comparison and, especially,
comparison against deep KT predictors, apples-to-oranges. It also invites
circularity: a scheduler evaluated in a simulator built from its own memory model
"grades its own homework," a failure mode we found in our own earlier system and
now control with independent simulator families.

## 2.3 The coupling assumption: prediction as the scheduling engine

A smaller body of work bridges the two communities — and every bridge we can find
assumes the equivalence we test. DKT itself proposes using the trained predictor to
*select the next exercise* and improve curricula [Piech et al. 2015 ✓]. KARL states
the pipeline outright — flashcard schedulers "rely on student models to predict
what students know … to select which cards to show next" — and, having improved
recall-prediction AUC and calibration, deploys the predictor to schedule [Shu et al.
2024 ✓]. MaiMemo's production system "alternates memory prediction and schedule
optimization" [Su et al. 2023 ✓]. Duolingo's scheduler simply *is* a recall-
probability model [Settles & Meeder 2016 ✓].

*Critical read.* These are exactly the works that make our target assumption
load-bearing, and none tests it. They validate the *predictor* (AUC, calibration)
and then either assume, or demonstrate only in a model-consistent setting, that the
better predictor schedules better. The nuance our paper insists on is visible right
here: KARL and MaiMemo import a **deep-KT-style, time-agnostic** notion of
prediction as the scheduling substrate, whereas HLR/FSRS schedule well because their
"prediction" is time-*derivative*. Conflating the two is the error; no prior work
separates them.

## 2.4 KT evaluation critiques

A reflective sub-literature questions how KT is measured. pyKT [Liu et al. 2022 ✓]
standardizes splits and exposes leakage and inflated AUC; calibration studies
(including KARL's [Shu et al. 2024 ✓]) argue accuracy alone is insufficient and push
for well-calibrated probabilities.

*Critical read.* These critiques stay *within* the prediction task: they make the
AUC number more honest, or add calibration as a second predictive desideratum. None
questions whether the prediction task is the *right* task for the downstream goal of
scheduling. A perfectly calibrated, leakage-free next-answer predictor can still be
a poor scheduler — indeed our Anki result shows a strong, calibrated predictor with
exactly zero scheduling competence. The evaluation debate has improved the metric
without asking whether it measures the thing scheduling needs.

## 2.5 Causal and off-policy evaluation in education

Educational logs are observational: the interval at each review was *chosen* by a
scheduler, so recall-vs-interval curves are confounded by selection (strong cards
get long gaps). Counterfactual and off-policy evaluation (OPE) address exactly this
kind of logged-decision data, and are standard in recommendation and RL, but their
use in SRS is sparse; the optimal-control formulation of Tabibian et al. [2019 ✓] is
the closest, and it evaluates within its own memory model rather than de-confounding
real logs.

*Critical read.* This is the methodological gap that lets the field read scheduling
quality off logs naively. The near-deterministic logging policies of deployed SRS
(FSRS/SM-2 "show when due") break importance-sampling OPE (degenerate propensities),
which is likely why de-confounded scheduling evaluation on real logs is rare. Our
FWL-residualized *scheduling-competence* metric is a direct response, and our
identifiability result (Prop 4) explains *why* the naive curve is flat and why the
magnitude question needs either interventional data or careful simulation.

## 2.5b Decision-focused learning and predict-then-optimize

Outside education, machine learning and operations research have studied exactly our
phenomenon: minimizing prediction error does not minimize the cost of the decision
that consumes the prediction. The *smart predict-then-optimize* framework formalizes
a predictive model's *decision regret* [Elmachtoub & Grigas, Management Science 2022
✓]; *task-based end-to-end learning* trains the predictor through the downstream
optimizer [Donti, Amos & Kolter, NeurIPS 2017 ✓]; and *decision-focused learning*
extends this to combinatorial and constrained programs, with a recent survey
[Wilder, Dilkina & Tambe, AAAI 2019 ✓; Mandi et al., JAIR 2024 ✓].

*Critical read.* This literature gives our result its name and its generality: recall
prediction is the predictive model, review scheduling is the downstream optimization,
and the prediction and decision losses come apart. Two things are new here. First, the
gap has not been identified in spaced repetition, where the field explicitly proposes
the predictor as the scheduling engine (§2.3). Second, most predict-then-optimize work
*fixes* the gap by training through the optimizer; we show that in this domain the
information scheduling needs is not merely down-weighted by the prediction loss but is
**not identifiable** from the observational logs (Prop 4), so end-to-end training on
logs cannot recover it either. Our result is thus a domain instance with a sharper,
identifiability-based obstruction.

## 2.6 The gap this paper fills

Across all six threads, the following has not been done:

1. **No one separates the two axes and measures them independently.** KT reports
   prediction; SRS reports (model-consistent) retention; the bridge papers assume
   the first implies the second. We rank a single pre-registered panel on *both*
   axes at once and find they anti-correlate.
2. **No one controls simulator circularity.** SRS evaluations typically live in a
   simulator sharing the scheduler's memory assumptions. We use three structurally
   independent memory families (continuous S/D, BKT, ACT-R) plus a simulator-free
   real-log test.
3. **No one establishes the decoupling as structural.** Prior critiques treat
   scheduling failures as fixable modeling deficiencies. We give a mechanistic
   account (level vs. slope; observational vs. interventional signal) and show — via
   a known-slope synthetic frontier and an honest negative ledger — that the
   decoupling follows from the *problem*, not the model class.
4. **No one offers a scheduler-centric, de-confounded evaluation.** We contribute a
   reusable protocol (independent-simulator panels + circularity controls) and a
   metric (FWL scheduling competence: the recall estimate's AUC lift beyond
   history-only card state), and we report the identifiability limit that bounds
   what real logs can establish.

In short, both communities optimize and report the *level* of recall probability,
while scheduling depends on its *time-derivative*; the literature has never measured
the two separately, so it has never noticed they pull apart. That is the gap we
close.
