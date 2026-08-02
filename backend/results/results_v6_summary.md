# Results v6 — Prediction ≠ Scheduling: a Cross-Dataset, Cross-Simulator Study

**One line.** Predicting whether a learner will recall an item and scheduling
when they should review it are *different skills that trade off against each
other* — and the reason is that recall prediction is dominated by *who* (student
ability) and *what* (item difficulty), while good scheduling depends on
forgetting-over-time, a signal that is nearly invisible in observational data
unless a scheduler has already created it.

**Status.** This supersedes the v5 write-up as the current evidence base. The v6
program deliberately stress-tested the v5 claims; several v5 headlines are
**narrowed or retracted** here (notably "GMT-SRS is the best scheduler"). The
empirical findings that survived are stronger and broader than the v5 story.
Figures: `results/final/figures/v6/`. Full plan + claim ledger: `PAPER_PLAN.md`.

---

## 1. Executive summary

| Finding | Status | Evidence |
|---------|--------|----------|
| Recall-prediction accuracy anti-correlates with scheduling quality | **Established, robust** | ρ = −0.81 / **−0.93 / −0.93** across THREE independent simulator families (S/D, BKT, ACT-R), perm p ≤ 5e-4; survives fair-policy + time-aware controls (F1) |
| Mechanism: prediction = who/what (ability + difficulty), not when | **Established, 4 domains** | standardised coefficients; difficulty+ability ≫ forgetting (F2); who/what confirmed on EdNet too |
| Forgetting only helps prediction once a scheduler creates it | **Established, 3 datasets** | forgetting model vs difficulty prior: ≈tie / prior-wins / forgetting-wins (F3) |
| Prediction ≠ scheduling holds on **real logs, no simulator** | **Established (Stage 1)** | de-confounded Anki eval: time-blind predictor AUC 0.645 → scheduling competence 0.000; time-aware methods > 0 (§4.5) |
| 1970s methods (SM-2, Leitner) out-schedule every deep KT model | **Established** | top of the scheduling axis in both simulators (F1) |
| Fitted DSR memory model helps on scheduler-spaced data | **Established (Anki only)** | FSRS 0.673 > default 0.647 > prior 0.607 |
| **GMT-SRS gives the best retention** | **RETRACTED** | 5/10 (BKT) and 6/10 (ACT-R); loses to SM-2/Leitner/FSRS/KARL/HLR in both independent worlds |
| **Learned transfer operator (the ML novelty)** | **Abandoned** | no transfer signal: +0.007 (ASSISTments), null (Duolingo) |

**Bottom line.** The paper's strength is an **empirical/analysis contribution**
(the anti-correlation + its mechanism + the cross-dataset forgetting gradient),
not a method contribution. Both proposed methods failed honest tests; the
empirical spine passed every one.

---

## 2. The anti-correlation (F1) — `f1_anticorrelation.png`

Across a pre-registered panel of 10 recall-estimating methods (SM-2, HLR, KARL,
DKT, DKVMN, GMT-SRS, FSRS, SAKT, AKT, Leitner), rank recall-prediction accuracy
(held-out AUC on real data) against scheduling quality (final retention in
simulation):

- **Family 1 — memory-model simulator** (continuous stability/difficulty,
  single-trace exponential forgetting): Spearman ρ = **−0.806**, perm p = 0.007.
- **Family 2 — independent BKT simulator** (discrete knowledge + slip/guess,
  geometric per-day decay): ρ = **−0.927**, perm p = 0.0003.
- **Family 3 — independent ACT-R simulator** (Anderson base-level activation:
  *multi-trace power-law* memory, logistic read-out, endogenous spacing effect —
  a power-law that is not FSRS's single-stability power-law): ρ = **−0.927**,
  perm p = 0.0003, over a wide retention range (0.36–0.85).

The best predictors (DKVMN, AKT, SAKT) are the worst schedulers; the weakest
predictors (KARL, Leitner, SM-2) are the best schedulers. The relationship holds
at ρ ≈ −0.93 across **three structurally different physics of memory** — none of
which is any scheduler's own belief — so it is not an artifact of the simulator
sharing physics with a scheduler. In the ACT-R world the mechanism is visible in
the traces: the deep models over-drill already-known items (in-session correct
0.85–0.92) and let near-threshold items lapse, collapsing final retention.

**Controls that it survived (Phase 1.5 / 1.6):**
- *Time-aware control (E2b).* A time-aware deep KT (DKT-Forget) predicts *better*
  than DKT but schedules *worse* — time-blindness is not the cause.
- *Fair-policy control (E2c).* Giving every deep model GMT-SRS's spacing
  mechanism lifts them +0.18 retention on average (so the naive argmin-P proxy
  *did* handicap them) — but the anti-correlation survives at ρ = −0.73
  (p = 0.014). The fair-policy ρ is the conservative headline; the naive proxy
  overstates the effect.

Sources: `phase1_gate_{panel,correlation}_v6.csv`,
`phase1_6_{fairpolicy,panel,correlation}_v6.csv`,
`phase2b_{independent_sim,correlation}_v6.csv`,
`phase2c_{actr_sim,correlation}_v6.csv`.

---

## 3. The mechanism (F2) — `f2_mechanism.png`

One standardised logistic model of recall, computed identically on the three
item-repeat datasets (leakage-safe features, per-user chronological 80/20):

| Dataset | item difficulty (what) | student ability (who) | forgetting/gap (when) | ΔAUC from forgetting |
|---------|----:|----:|----:|----:|
| ASSISTments | 0.42 | 0.64 | **−0.02** | +0.003 |
| Duolingo | 0.29 | 0.50 | **−0.05** | −0.000 |
| Anki | 1.36 | 0.08 | **−0.37** | −0.005 |

- **Difficulty and ability dominate everywhere.** (On Anki, difficulty dominates
  and ability is small because cards are per-user, so between-card difficulty is
  the separable signal.)
- **The forgetting coefficient grows ~18× across the gradient** (−0.02 → −0.37),
  strongest exactly where the scheduler creates near-threshold reviews (Anki).
- **Crude time features add ~no held-out AUC** (ΔAUC ≈ 0 or slightly negative)
  because of temporal covariate shift over the chronological split — yet the
  *coefficient* confirms the signal is real and growing. Extracting it needs a
  proper stability model (see §4), not a raw log-gap feature.

**4th domain (breadth).** EdNet (TOEIC test-prep, 11.8M interactions, 93k users):
difficulty +0.84, ability +0.38 dominate; temporal features add ΔAUC +0.002.
EdNet is single-exposure (14% repeat), so it confirms the *who/what* half, not
the item-forgetting gradient. Source: `mechanism_crossdataset_v6.csv`.

---

## 4. The forgetting gradient (F3) — `f3_gradient.png`

Does a forgetting model beat a plain difficulty prior at predicting held-out
recall?

| Dataset | Timestamps | Review pattern | Forgetting model | Difficulty prior | Winner |
|---------|-----------|----------------|-----------------:|-----------------:|--------|
| ASSISTments | synthetic | arbitrary | 0.627 (MemoryModel) | 0.626 | ≈ tie |
| Duolingo | real | massed practice (68% <2.4h) | 0.537 (MemoryModel) | 0.626 | **prior** |
| Anki | real | scheduler-spaced | **0.673 (FSRS)** | 0.613 | **forgetting** |

The discriminator is **not** real-vs-synthetic timestamps — it is whether reviews
were spaced near the forgetting threshold. **Forgetting only becomes a usable
predictive signal once scheduling has created it.** This is the deep form of the
thesis: you need scheduling to *see* forgetting, and forgetting to *schedule*, so
observational recall prediction (what deep KT excels at) is near-blind to what
scheduling actually needs. Sources: `{memory,duolingo,anki}_fit_eval_v6.csv`,
`mechanism_crossdataset_v6.csv`.

---

## 4.5 Prediction ≠ scheduling on real logs, no simulator (E7, Stage 1)

The standing weakness (§6) is that scheduling quality was measured only in
simulation. Real Anki logs record the outcome at the interval Anki actually
chose, but two obstacles block a naive read: the counterfactual ("what if
scheduler X had picked a different interval?") is unobserved, and — the deeper
problem — **a competent scheduler's whole job is to drive recall to a constant
target, which flattens the forgetting curve in its own logs.** On 15 collections
(298k reviews with ≥1 prior exposure) the *raw* recall-vs-interval curve is nearly
flat (0.872 at <1 day → 0.841 at 90+ days) **only because Anki gave the long
intervals to strong cards** (mean past-recall 0.53 → 0.91 across the same buckets).
This is a clean, real-data demonstration of why you cannot read scheduling — or
even a forgetting curve — off logs generated by a good scheduler.

**De-confounded interval-sensitivity (FWL residualization).** Using leakage-safe,
method-agnostic, history-only card-state features
`X_state = [review_index, past_recall_rate, past_mean_rating, cum_prior_lapses,
log_prev_interval]`, we residualize both the outcome and the interval on `X_state`.
The residual forgetting slope goes **negative** — `corr(I_resid, y_resid) = −0.085`
— i.e. once card-state is controlled, longer-than-expected intervals *do* lower
recall: the curve the selection bias hid reappears. Each method's **scheduling
competence** is the held-out AUC lift its R̂ adds on top of `X_state`, which
isolates the interval/forgetting signal from the who/what signal.

| Method | Prediction AUC | Scheduling competence | corr(R̂_resid, y_resid) |
|--------|---:|---:|---:|
| FSRS (fitted) | 0.674 | **+0.024** | 0.149 |
| **DifficultyPrior** (time-blind control) | **0.645** | **−0.000** | 0.000 |
| SM-2 | 0.630 | +0.014 | 0.092 |
| Leitner | 0.579 | +0.011 | 0.080 |
| HLR | 0.556 | +0.002 | 0.033 |

Two results. **(a) The metric is validated by its control:** the time-blind
`DifficultyPrior` is the *2nd-strongest predictor* (AUC 0.645) yet has *exactly
zero* scheduling competence — a strong recall predictor that contributes nothing
to the scheduling decision, on 100 % real outcomes with no simulator. That single
point is the thesis. **(b) Time-aware methods separate cleanly** and order
sensibly (fitted FSRS on top). The competence magnitudes are honestly small
(0.002–0.024) *because* a well-scheduled log has already flattened most of the
forgetting signal — a principled reason the *magnitude* of scheduling differences
still needs simulation, even though the *direction* is now confirmed on real data.

**Stage 2 — not viable on Anki (documented negative).** We probed retraining the
deep KT models on Anki to complete the 10-method scatter. It fails for a
structural, not incidental, reason: Anki's data shape is a handful of very long
per-collection flashcard streams over **47k single-user, sparse items** (median 6
reviews/card), whereas the KT sequence models suit many short sequences over ~100
dense skills (ASSISTments). Trained on the 15-collection Anki set, **DKT reaches
Pred_AUC = 0.497 — indistinguishable from random** (training loss 0.694 → 0.658);
it cannot be honestly placed on the real-Anki prediction axis. This does not
weaken the result: the time-blind `DifficultyPrior` control already supplies the
decisive high-prediction / zero-scheduling point on real data, and the deep KT
models' zero scheduling competence is anyway *structural* (they never ingest
elapsed time). The 10-method anti-correlation therefore stays a simulation result
(F1); its *direction* is confirmed on real logs by Stage 1. Source:
`anki_ope_v6.csv`, `scripts/run_anki_ope.py`,
`scripts/_anki_ope_stage2_probe.py`.

---

## 5. What was refuted or abandoned (honest ledger)

- **"GMT-SRS is the best scheduler" — RETRACTED.** Under the independent BKT
  simulator it ranks 5/10, and under the independent ACT-R simulator 6/10, losing
  to SM-2, Leitner, FSRS, KARL, and HLR in both
  (it only beats the deep models). The v5 win was home-field advantage from a
  simulator that shared GMT-SRS's memory physics. GMT-SRS is demoted to one point
  in the analysis, not "our system."
- **Learned transfer operator (v6's intended ML novelty) — ABANDONED.** Transfer
  carries almost no signal: +0.007 AUC on ASSISTments, a null ΔAUC of −0.0001 on
  Duolingo. There is nothing to learn.
- **Fitted DSR on synthetic/massed data — no benefit.** Fitting a forgetting
  curve does not beat defaults on ASSISTments or Duolingo (no forgetting signal).
  It *does* help on Anki (§4) — the one survivor among the method contributions.

---

## 6. Standing caveats

- The *magnitude* of scheduling differences is measured in **simulation** (two
  independent families); the **direction** (prediction ≠ scheduling) is now also
  confirmed on **real Anki logs** with no simulator (§4.5), which retires the
  first-order form of this caveat. What remains simulation-only is the size of the
  retention gap between schedulers — because a competently-scheduled log flattens
  the forgetting signal by construction. Note Anki *cannot* test GMT-SRS's
  transfer/concept-pool formulation (flashcards have no concept graph), so the
  circularity fix for that specific method rests on the independent-simulator panel.
- The BKT world is deliberately hard (base correct ≈ 0.28), which compresses the
  retention range; the *ranking* (and hence ρ) is the robust quantity, not the
  absolute retention.
- The forgetting *alarm* on Anki is honestly moderate (calibrated ECE 0.09,
  catches 55% of lapses at precision 0.28, ~1.4× base) — not a dramatic
  sharpening over ASSISTments in relative terms.
- ASSISTments timestamps are synthetic (ordinal); all its elapsed-time quantities
  are approximations.

---

## 7. Open decisions & next steps

- **Framing:** empirical/analysis paper vs. keep chasing a method contribution.
  Evidence strongly favours the empirical framing; user deferred, pending breadth.
- **Venue:** education-data (EDM/LAK/AIED) is the natural home; an ML
  analysis/benchmark track is possible given the counterintuitive result; deferred.
- **Optional strengthening:** a 2nd independent simulator family (IRT/FSRS-driven);
  more domains for the anti-correlation (heavy — needs a sim per dataset); the
  secondary Anki interval-policy check; Eedi/engineering datasets.

---

## 8. Artifact index (v6)

```
results/
  phase1_gate_{panel,correlation}_v6.csv        anti-correlation, 10-method gate
  phase1_5_{panel,correlation}_v6.csv           time-aware control (DKT-Forget)
  phase1_6_{fairpolicy,panel,correlation}_v6.csv fair-policy control
  phase2b_{independent_sim,correlation}_v6.csv  independent BKT simulator (E6)
  phase2c_{actr_sim,correlation}_v6.csv         independent ACT-R simulator (E6, 3rd family)
  memory_fit_eval_v6.csv / memory_params_v6.json     ASSISTments DSR fit
  duolingo_fit_eval_v6.csv / duolingo_transfer_v6.csv Duolingo fit + transfer
  anki_fit_eval_v6.csv / anki_prediction_v6.csv       Anki DSR fit + alarm
  anki_ope_v6.csv                               real-log scheduling eval (E7, Stage 1)
  mechanism_crossdataset_v6.csv                 who/what/forgetting coefficients
  final/figures/v6/{f1_anticorrelation,f2_mechanism,f3_gradient}.png
src/reinforcement_learning/{bkt_learner,actr_learner}.py  independent-family learners (BKT, ACT-R)
src/baselines/{fsrs,leitner,sakt,akt,dkt_forget,spacing_policy}.py   new methods
scripts/{run_phase1_gate,run_phase1_5_timeaware,run_phase1_6_fairpolicy,
         fit_dsr,fit_memory_model,fit_duolingo,fit_anki,run_anki_prediction,
         run_duolingo_transfer,run_mechanism_crossdataset,run_anki_ope,
         run_phase2b_independent_sim,run_phase2c_actr_sim,generate_figures_v6}.py
```
