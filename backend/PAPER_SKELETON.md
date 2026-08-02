# Paper Skeleton — "Prediction ≠ Scheduling"

**Status legend:** ✅ evidence in hand · ✍️ needs prose only · 🔲 needs new work
(none currently gating) · 💭 decision open.

Working thesis (one sentence): *Being an accurate recall predictor and being a
good review scheduler are different, tradeable skills — because recall prediction
is dominated by who (ability) and what (item difficulty), while scheduling depends
on forgetting-over-time, a signal nearly invisible in observational data until a
scheduler has already created it.*

---

## Title (options)
1. **Prediction ≠ Scheduling: Why Better Knowledge-Tracing Models Make Worse Spaced-Repetition Schedulers**
2. Good Predictors, Bad Schedulers: A Cross-Simulator, Cross-Dataset Study of Spaced Repetition
3. The Forgetting Blind Spot: Recall Prediction and Review Scheduling Are Different Skills

*Lead with #1 — states the counterintuitive result, names the two communities (KT + SRS).*

---

## Abstract (✍️ — all numbers in hand)
- Deep knowledge tracing (KT) has driven recall-prediction AUC up; the field
  assumes better prediction ⇒ better scheduling.
- We show the opposite: across a pre-registered panel of 10 methods, recall-
  prediction accuracy **anti-correlates** with scheduling quality (ρ ≈ −0.8 to
  −0.93) under **three independent simulator families** (continuous S/D, BKT,
  ACT-R), and the *direction* replicates on **real Anki logs** with no simulator.
- Mechanism: a standardised decomposition on 4 datasets shows recall is a
  *who/what* problem (ability + difficulty dominate); the forgetting term only
  becomes usable once a scheduler has spaced reviews near threshold.
- Implication: KT leaderboards optimise a quantity only weakly related to what
  adaptive scheduling needs; we argue for scheduler-centric evaluation.
- We include an honest negative ledger (a proposed graph-transfer scheduler and a
  learned transfer operator both fail their own tests), which sharpens rather than
  weakens the empirical claim.

---

## 1. Introduction (✍️)
- Hook: SRS is everywhere (Anki, Duolingo); KT is a large ML subfield; both aim at
  "will the learner recall this?" — the tacit assumption is that a better answer to
  that question yields better review timing.
- The gap: nobody separates the *prediction* axis from the *scheduling* axis and
  measures their relationship. When you do, they come apart.
- Contributions (bulleted, each → its section):
  1. The anti-correlation, robust across 3 simulator families + real logs (§4).
  2. A mechanistic explanation via a standardised who/what/when decomposition on
     4 datasets (§5).
  3. The forgetting gradient: forgetting is predictively usable only where a
     scheduler created it (§6).
  4. An honest negative ledger that rules out the obvious "just build a better
     model" escape (§7).
- Framing note 💭: empirical/analysis contribution, not a new method. Venue call
  EDM/LAK/AIED vs. ML analysis track still open.

## 2. Related Work (✍️)
- Knowledge tracing: DKT, DKVMN, SAKT, AKT, DKT-Forget — prediction-AUC focus.
- Spaced repetition / scheduling: SM-2, Leitner, HLR, FSRS/DSR, KARL.
- Memory models: ACT-R base-level activation, BKT, FSRS power-law.
- OPE / evaluation of adaptive instruction; simulator-based evaluation and its
  circularity risk. Position: we are the first to directly test the prediction–
  scheduling relationship and to control simulator circularity with multiple
  independent families.

## 3. Problem Setup & Definitions (✍️)
- **Prediction task:** held-out recall AUC on real data (leakage-safe streaming
  features; per-user chronological 80/20). Harness: `EvaluationHarness`.
- **Scheduling task:** final retention under simulation (episode protocol in
  `_sim_common.run_sim`); + real-log competence (§6.x).
- The 10-method panel (pre-registered): SM-2, HLR, KARL, DKT, DKVMN, GMT-SRS,
  FSRS, SAKT, AKT, Leitner.
- Datasets: ASSISTments, Duolingo (real ts), Anki (real ts, scheduler-spaced),
  EdNet (breadth). Table of sizes/timestamp-type/review-pattern. ✅

## 4. The Anti-Correlation ✅ → **Figure 1** (3-panel)
- Result: ρ = −0.806 (Family 1), −0.927 (BKT), −0.927 (ACT-R); perm p ≤ 5e-4.
- Why three families: circularity control — none shares a scheduler's belief;
  the three are structurally different memory physics (exponential single-trace /
  discrete geometric / power-law multi-trace). Direction is invariant to physics.
- Controls (§4.x): time-aware (DKT-Forget predicts better, schedules worse) and
  fair-policy (give every deep model the spacing mechanism; ρ still −0.73).
- Anchors: `phase1_gate_*`, `phase2b_*`, `phase2c_*`, `phase1_6_*`.

## 5. Mechanism: Recall Is a Who/What Problem ✅ → **Figure 2**
- Standardised logistic decomposition (identical model, 3 item-repeat datasets):
  difficulty + ability dominate; forgetting coefficient small but grows −0.02 →
  −0.05 → −0.37 (ASSISTments → Duolingo → Anki). EdNet confirms who/what (4th).
- Interpretation: the signal deep KT excels at (who/what) is orthogonal to what a
  scheduler needs (when). Anchor: `mechanism_crossdataset_v6.csv`.

## 6. The Forgetting Gradient ✅ → **Figure 3**
- Forgetting model vs difficulty prior: ≈tie (ASSISTments) / prior-wins (Duolingo,
  massed) / forgetting-wins (Anki, scheduler-spaced).
- Deep form of the thesis: you need scheduling to *see* forgetting and forgetting
  to *schedule*; observational prediction is near-blind to it.
- Anchors: `{memory,duolingo,anki}_fit_eval_v6.csv`.

### 6.x Real-log confirmation, no simulator ✅ → (new **Figure 4**, optional)
- De-confounded interval-sensitivity on Anki: selection bias flattens raw recall;
  FWL residualization recovers the forgetting slope (−0.085).
- The time-blind DifficultyPrior is a strong predictor (AUC 0.645) with **zero**
  scheduling competence — the thesis on 100% real outcomes.
- Note the identifiability limit: a competent scheduler flattens the forgetting
  curve in its own logs, which is *why* magnitude needs simulation but direction
  does not. Anchor: `anki_ope_v6.csv`.

## 7. What Doesn't Work — Honest Ledger ✅ (differentiator)
- GMT-SRS (proposed graph-memory scheduler): wins only in its home simulator;
  5/10 (BKT), 6/10 (ACT-R). Retracted.
- Learned transfer operator (intended ML novelty): no signal (+0.007 / null).
- Fitted DSR: helps only on scheduler-spaced Anki.
- Message: the "just train a bigger model / add transfer" escape is closed; the
  anti-correlation is structural, not a modelling artefact.

## 8. Discussion & Implications (✍️)
- KT leaderboards optimise a proxy weakly related to scheduling utility.
- Recommendation: report scheduler-centric metrics; use independent-simulator
  panels to avoid circularity; treat time-awareness as first-class.
- Who should care: KT researchers, SRS product teams, EDM/LAK methodologists.

## 9. Limitations (✍️ — already drafted in summary §6)
- Magnitude of scheduling gaps is simulation-based (direction is not).
- Anki cannot test concept-graph transfer (no graph).
- ASSISTments timestamps synthetic; Anki alarm moderate; BKT world compressed.

## 10. Conclusion (✍️)
- Prediction and scheduling are different skills; here's the mechanism and the
  evidence across simulators, datasets, and real logs.

---

## Figure / Table manifest
| Asset | Status | Source |
|---|---|---|
| F1 anti-correlation (3-panel) | ✅ | `results/final/figures/v6/f1_anticorrelation.png` |
| F2 mechanism (who/what/when) | ✅ | `f2_mechanism.png` |
| F3 forgetting gradient | ✅ | `f3_gradient.png` |
| F4 real-log competence (optional) | 🔲 build | `anki_ope_v6.csv` |
| T1 dataset summary | ✍️ | assemble |
| T2 10-method panel × 3 sims | ✍️ | `phase1_gate/phase2b/phase2c` |
| T3 mechanism coefficients | ✅ | `mechanism_crossdataset_v6.csv` |

## Open decisions 💭
- **Venue:** EDM/LAK/AIED (natural home) vs. ML analysis/benchmark track.
- **F4:** build the real-log competence figure, or keep Stage 1 as a table.
- **Scope of §7:** how prominently to feature the negative ledger (recommend
  prominent — it's a differentiator and pre-empts the obvious reviewer objection).
