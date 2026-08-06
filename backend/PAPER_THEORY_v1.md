# Why Prediction and Scheduling Decouple: A Theoretical Account

*Draft v1 of the theory section (addresses reviewer observations 1, 3, and part of
2 and 5). Stylized results under stated assumptions; the goal is a conceptual
foundation that **predicts** the empirical findings already in the paper, not a
fully general proof. Each result closes with the empirical number it explains.*

---

## 4.1 Setup: one recall model, two tasks

We adopt the recall model that our own strong schedulers (HLR, FSRS, DSR) already
assume, so the theory speaks the field's language rather than an invented one. For
learner `u`, item `i`, and elapsed gap `t` since the item was last seen, let the
log-odds of recall be

```
        logit p_ui(t) = m_ui  −  c_i · g(t)
                        └───┘    └───────┘
                        level    forgetting
        m_ui = a_u − d_i        (learner ability − item difficulty)
        c_i  = β · θ_i ≥ 0      (per-item forgetting rate, global scale β)
        g(t)                    monotone ↑, g(0)=0   (forgetting kernel, e.g. log(1+t))
```

Two quantities, doing two different jobs:

- the **level** `m_ui` is *time-invariant* — it is *who* (ability) and *what*
  (difficulty);
- the **forgetting term** `c_i · g(t)` is the *time-varying* part — it is *when*.

**The two tasks.**

- **Prediction.** Score interactions so the score is concordant with the outcome
  `y` (AUC), or so predicted `p̂` is calibrated (log-loss). The Bayes-optimal
  predictor on the observed data distribution `D_obs` is `p_ui(t)` itself.
- **Scheduling.** Choose the review gap `t` to keep recall at a target
  retrievability `r*` (the threshold policy used by FSRS/SM-2), i.e. solve
  `p_ui(t*) = r*`. Equivalently `g(t*) = (m_ui − logit r*) / c_i`.

The single line that drives everything below:

> **Prediction is a question about the *level* `m`. Scheduling is a question about
> the *slope* `c_i`.** The optimal review gap `t*` depends on `c_i` and is
> *invariant to `m`* only through a shift; its sensitivity — how wrong you are if
> you misjudge the card — is governed entirely by the forgetting rate `c_i`.

We now show (i) prediction barely needs the slope, (ii) observational data hides
the slope, (iii) therefore the two skills separate and, under realistic logging,
anti-correlate, and (iv) the slope's *magnitude* is not recoverable from logs at
all — so simulation is necessary, not lazy.

---

## 4.2 Proposition 1 — Prediction is dominated by the level (who/what)

**Claim.** When the level varies much more than the forgetting term across the data,
`Var(m) ≫ Var(c·g(t))`, a predictor that estimates `m` well and ignores forgetting
(`ĉ = 0`) attains AUC within `O(Var(c·g)/Var(m))` of the Bayes optimum. Hence the
AUC objective assigns almost no reward to estimating the slope.

**Sketch.** Ranking accuracy (AUC) depends on how well the score orders pairs by
their true log-odds `ℓ = m − c·g(t)`. Decompose `Var(ℓ) = Var(m) + Var(c·g) −
2Cov(m, c·g)`. A level-only score `ŝ = m̂` induces the same ordering as `ℓ`
except for the pair-reversals caused by the `c·g` component; the fraction of
discordant pairs it creates is `O(Var(c·g)/Var(m))` to first order. When the
forgetting term is a small share of total variance, that penalty is negligible, so
`dAUC/dĉ ≈ 0` near `ĉ = 0`. A model can therefore drive its slope estimate to zero
and lose essentially no AUC. ∎ (stylized)

**What it explains.** The who/what/when decomposition (§3.2): coefficients of
`0.42–1.36` (difficulty) and `0.08–0.64` (ability) versus `−0.02 → −0.05` for
forgetting on the non-spaced datasets. Prediction *is* a who/what problem because
the objective barely pays for the when. This is why the strongest predictors
(DKVMN, AKT) can be time-blind and still win on AUC.

---

## 4.3 Proposition 2 — Observational data biases the slope toward zero

**Claim.** Under any competent logging policy — one that gives stronger cards longer
gaps — the slope estimated from observational recall is biased *toward zero* (and
can flip sign). Fitting the data *better* does not fix this; it entrenches it.

**Sketch (omitted-variable bias).** Write `z = g(t)`. The truth is `ℓ = m − c·z`
with `c > 0`. A competent scheduler sets long gaps for high-strength cards, so
`Cov(m, z) > 0`. Regressing the outcome log-odds on `z` *without* controlling for
the level gives

```
   ĉ_naive coefficient on z  =  Cov(ℓ, z)/Var(z)
                             =  Cov(m − c·z, z)/Var(z)
                             =  −c  +  Cov(m, z)/Var(z).
                                       └──────┬──────┘
                                        selection term > 0
```

The selection term is positive, so the estimated forgetting effect `−c` is pulled
toward `0` — and if selection is strong, the fitted recall-vs-gap curve is flat or
even *rising*. To recover the true `−c` you must residualize outcome and gap on the
level / card-state first (Frisch–Waugh–Lovell), which is exactly the de-confounding
step in §3.4. ∎

**What it explains.** The raw Anki curve is nearly flat (`0.872 → 0.841` over
`<1d → 90d+`) *because* long gaps went to strong cards (past-recall `0.53 → 0.91`);
after FWL residualization the true slope reappears negative (`corr = −0.085`, §3.4).
Proposition 2 says that flat curve is not noise — it is the *predicted* signature of
a competent logging policy.

---

## 4.4 Proposition 3 (numbered Proposition 1 in the paper) — Scheduling regret is governed by the slope, not by AUC

**Proposition 3 (regret identity).** Under the threshold policy with the level known,
the recall a scheduler achieves depends only on the ratio of the true to the believed
forgetting slope, a quantity the prediction objective (AUC) does not constrain.
Consequently the AUC-optimal and the regret-optimal predictor need not coincide.

> *Scope.* The provable core is the exact regret identity below. The stronger
> statement — that the two are not merely decoupled but *negatively* related — needs
> an auxiliary assumption (shared representational capacity, or the selection bias of
> Prop 2) and is **not proved here**. We state it as a mechanism and *exhibit* it on
> synthetic ground truth in §4.8 (Illustration 1). We deliberately do **not** call it
> a theorem.

**Scheduling regret depends only on the slope.** Under the threshold policy, an
estimate `ĉ_i` schedules the gap `t̂` solving `m̂ − ĉ_i · g(t̂) = logit r*`. The
recall actually obtained is

```
   logit p_achieved = m − c_i · g(t̂)
                    = logit r*  +  (m − logit r*)·(1 − c_i/ĉ_i)   when m̂ = m.
                                                    └────┬────┘
                                              pure slope-ratio error
```

So even with the level estimated *perfectly* (`m̂ = m`, i.e. a top predictor),
scheduling regret is controlled by the ratio `c_i/ĉ_i` — a quantity AUC does not
constrain. Two corollaries:

**Corollary (decoupling — provable).** Vary how much a model weights the forgetting
term. AUC is flat in that weight (Prop 1) while regret is steep in it (the identity
above) — so `argmax AUC` and `argmin Reg` need not coincide. This much follows
directly from Prop 1 and the identity.

**Mechanism (anti-correlation — illustrated, not proved).** Two auxiliary forces
would make the slope *worse* precisely as AUC gets *better*:
- *(shared capacity)* a fixed representation split between fitting `m` and fitting
  `c` — reallocating capacity toward `m` raises AUC and lowers slope fidelity;
- *(selection, Prop 2)* the more a model trusts the observational fit — which
  higher-AUC models do — the more its slope is attenuated toward 0, so `ĉ_i < c_i`,
  giving `c_i/ĉ_i > 1`: systematic **over-spacing**, and near-threshold items lapse.

Either force would yield `higher AUC → worse retention`, the observed negative rank
correlation. We do not prove this direction in general; we exhibit it on a
known-slope synthetic world in §4.8 (Illustration 1).

**What it explains.**
- The headline anti-correlation (ρ = −0.81 / −0.93 / −0.93 naive; −0.73 fair-policy,
  §3.1) is now a *predicted mechanism*, not a surprise.
- The ACT-R trace where deep models keep in-session accuracy high (0.85–0.92) but
  final retention collapses (0.36–0.55): over-spacing from an attenuated slope makes
  near-threshold items lapse — exactly the `c_i/ĉ_i > 1` regime.
- **DifficultyPrior competence = 0 at AUC 0.645** (§3.4): a pure level model has
  `ĉ = 0` by construction; the slope-ratio error is total, so scheduling competence
  is zero *regardless* of how high its AUC is. A direct corollary, not a coincidence.
- **Fair-policy survival** (ρ = −0.73, §3.1 E2c): handing deep models the *spacing
  mechanism* does not hand them the correct *slope estimate* `ĉ_i`; they still infer
  it from observational data (Prop 2), so they still space wrongly. Proposition 3
  with the mechanism predicts the fix helps but does not close the gap.
- **DKT-Forget** predicts better yet schedules worse (§3.1 E2b): adding a clock lets
  a model read `g(t)`, but it is still fit to observational recall where `c` is
  unidentified/attenuated — so a better level fit (higher AUC) rides on top of a
  still-broken slope.

---

## 4.5 Proposition 4 (numbered Proposition 2 in the paper) — Non-identifiability of the forgetting slope under deterministic logging

This is the paper's load-bearing formal result, and it is a genuine proposition with
a proof, not an illustration.

**Setup.** Each review has a card state `s ∈ S` (encoding the learner's ability, the
item's difficulty, and review history), an interval `t`, and a binary outcome `y`.
The recall model is `logit Pr(y = 1 | s, t) = m(s) − c · g(t)`, with `g` a known,
strictly increasing kernel and `c > 0` the forgetting slope to be identified. Data
are generated by a **logging policy** that chooses the interval as a function of
state, `t = π(s)`, and the analyst observes i.i.d. triples `(s, t, y)`.

**Assumption (nonparametric level).** The level `m(·)` is unrestricted — any
measurable function of `s` is admissible. This is the honest and conservative
assumption: the analyst does not know the true functional form of ability × difficulty
× history, so `m` is estimated flexibly. We flag where it bites below.

**Proposition 4.** Under the nonparametric-level assumption, if the logging policy `π`
is deterministic then the slope `c` is **not identified** from the observational
distribution of `(s, t, y)`: there is a one-parameter family of parameters
`(c′, m′(·))`, `c′` ranging over all of `ℝ`, that induce *exactly* the same
distribution of observables. Identification requires exogenous interval variation,
`Var(g(t) | s) > 0`.

**Proof.** Because `π` is deterministic, `t = π(s)` and hence `g(t) = g(π(s)) =: h(s)`
is a fixed function of `s`. The linear predictor at state `s` is therefore
`η(s) = m(s) − c · h(s)`. Fix any `c′ ∈ ℝ` and define an alternative level
`m′(s) := m(s) − (c − c′) · h(s)`. Then for every `s`,

```
   η′(s) = m′(s) − c′·h(s) = m(s) − (c − c′)h(s) − c′h(s) = m(s) − c·h(s) = η(s).
```

So `(c′, m′)` yields the identical conditional law `Pr(y | s)` for all `s`, and the
identical interval `t = π(s)`; the two parameterizations are observationally
indistinguishable in `(s, t, y)`. Since `c′` was arbitrary, `c` is not identified.
The likelihood is flat along `{(c′, m′) : c′ ∈ ℝ}`, so no amount of additional data
under `π` selects `c`. ∎

**Remark (identification by functional form).** The absorption step needs `m′(s) =
m(s) − (c − c′)h(s)` to be an admissible level, i.e. `m` must be able to represent
`h(s) = g(π(s))`. If `m` is restricted to a class that *cannot* reproduce `h` (e.g.
linear in a low-dimensional feature set), `c` becomes partially identified — but only
through that functional-form restriction. Such "identification by functional form" is
fragile (it evaporates if the level class is enriched to include `h`), so we do not
rely on it; the non-identification result is the conservative statement.

**Corollary (near-deterministic logging).** Real schedulers are near-deterministic,
and some inject interval jitter on purpose (Anki adds fuzz), so `Var(g(t) | s) = ε`
with `ε > 0` small. Then `c` is identified in principle, but the collinearity is only
weakly broken: the information about `c` scales with `ε`, so any estimator has variance
of order `1/ε` and is high-variance in finite samples. The exact result is
"deterministic ⇒ not identified"; the practical regime is "near-deterministic ⇒ weakly
identified, high-variance." This is exactly why our real-log **scheduling competence**
(SC) is a *floor* on scheduling value rather than a measurement (§4.5 → contributions):
on competently-scheduled logs `ε` is tiny, so SC is small and low-power precisely where
scheduling is already good.

The mechanism is exact collinearity: under deterministic logging the forgetting term
is absorbable into the level, so the logs cannot separate "forgot because time
passed" from "the scheduler chose this interval because the card was weak."

**Two consequences, both answering reviewers.**

1. **Identifiability, not data hunger (Observation 2).** More real logs do not help —
   the deficiency is structural. So "we validate *direction* on real data but need
   simulation for *magnitude*" is a **proved proposition** (Prop 4), not an apology.
   Real interventional data (randomized intervals) or a simulator with a known slope
   are the *only* ways to recover magnitude, and both are legitimate.
2. **The gradient is predicted (Observation 3).** `c` becomes identifiable only where
   the scheduler injected gap variation near threshold. This is the ASSISTments
   (≈tie) → Duolingo (prior wins) → Anki (forgetting wins) gradient of §3.3:
   forgetting is learnable *only where scheduling created the variation to learn it
   from*. "You need scheduling to see forgetting, and forgetting to schedule" is a
   corollary of Proposition 4.

---

## 4.6 What the theory buys each reviewer observation

| Reviewer point | Theoretical result | Empirical result it now *predicts* |
|---|---|---|
| **1 — no *why*** | Props 1–4 (level dominance, attenuation, regret identity, non-identifiability) | the whole conceptual spine |
| **3 — is it fundamental?** | Prop 3 (regret depends on the slope, not AUC) + the DFL/predict-then-optimize framing | anti-corr under 3 sim families; fair-policy survival; DKT-Forget |
| **2 — too simulator-driven** | Prop 4 (magnitude non-identifiable from deterministic logs) | reframes the sim reliance as necessary; explains §3.3 gradient |
| **5 — contribution** | Props 1–4 = a *theoretical insight* the field can cite | plus the competence metric (primary) and protocol (secondary) |

The point to stress in the paper: **the theory is not bolted on — every empirical
result already in the manuscript is a corollary of it.** That coherence (one model
retro-predicts the anti-correlation, the flat Anki curve, the zero-competence
DifficultyPrior, the fair-policy survival, the DKT-Forget reversal, and the
ASSISTments→Duolingo→Anki gradient) is what turns "a good analysis" into "a solid
research contribution."

---

## 4.7 Honest scope / assumptions (to state plainly in the paper)

- Props 1 and 3 are **first-order / stylized** under the logistic level+forgetting
  model (a conceptual foundation, not a general impossibility proof); Prop 4 is exact.
  The anti-correlation *direction* (§4.4 Mechanism) is illustrated on synthetic data,
  not proved. Worth tightening before submission: exact regularity conditions on `g`,
  and a formal statement of the capacity-tradeoff behind the Mechanism.
- The threshold/retention scheduling objective is the FSRS/SM-2 family. A short
  remark should note that a myopic argmin-probability policy is a special case and
  that lookahead policies are scoped as future work (already flagged in §10).
- **One clean confirmation experiment (Step 2 companion):** on synthetic data where
  the ground-truth slope `c_i` is known, fit predictors along the AUC↔slope-weight
  axis and plot the (AUC, scheduling-regret) frontier. If the §4.4 Mechanism is right
  the frontier is flat-then-adverse: AUC rises while regret is unmoved or worsens.
  This is the figure that makes the mechanism empirical rather than merely asserted.

---

## 4.8 Empirical confirmation (Step 2 — done)

Two experiments now test the theory directly rather than restating §3.

**Illustration 1 — the frontier on a known-slope synthetic world** —
`run_theory_frontier.py` → `results/theory_frontier_v6.csv`, `f7_theory_frontier.png`.
We set the ground-truth level and per-item forgetting slope `c_i`, generate
observational logs under a competent (selection-biased) logging policy, hold a
who/what level estimate fixed, and sweep the believed slope `ĉ`. Results (seed-robust
over 5 seeds):

| Quantity | Value | Predicted by |
|---|---|---|
| true slope `c̄` | 0.86 | — |
| slope that maximizes **prediction AUC** | 0.17  (≈ 0.2·`c̄`) | Prop 2 (attenuation) |
| slope that maximizes **scheduling quality** | 0.98  (≈ `c̄`) | — |
| scheduling quality at the AUC-optimal slope | 0.64 | Prop 3 / Mechanism |
| scheduling quality at the slope-correct oracle | 0.92 | — |
| **quality gap (oracle − AUC-pick)** | **+0.28 – +0.37** | Mechanism |
| AUC cost to move from AUC-pick to oracle | only 0.08 | Prop 1 (flat AUC) |
| ρ(AUC, scheduling) along the tradeoff region | **−1.00** (all seeds) | Mechanism |

A **sensitivity sweep** over the level/slope variance ratio `Var(m)/Var(c·g)`
(right panel of `f7`) shows the effect scales as the theory predicts. The *primary*
signal is the **attenuation ratio**, which is **monotone** across the sweep: as the
level dominates more (the empirical regime, §3.2), the AUC-optimal slope attenuates
from 0.60 down to 0.00. The oracle−AUC scheduling gap is *secondary* evidence; it
widens with level dominance, peaks near 0.31, and eases slightly at extreme level
spread, where some items fall below the recall target and cap the achievable gap (we
plot the raw output, unsmoothed). This is the knob Prop 1 identifies, swept end to
end.

Reading: the AUC-optimal predictor uses a slope one-fifth of the truth and schedules
far worse than the oracle, and moving to the oracle costs almost no AUC — the
decoupling (Prop 1, Prop 3) and the anti-correlation Mechanism, exhibited on ground
truth and shown to scale with the level/slope variance ratio.

**(b) The double dissociation on real data** — `run_shortcut_ablation.py`
→ `results/shortcut_ablation_v6.csv`, `f8_shortcut_ablation.png`, plus the FWL
competence from `run_anki_ope.py`.

- *Leg 1 (prediction = who/what).* Ablating who/what from a held-out predictor
  craters AUC (−0.258 ASSISTments, −0.206 Duolingo, −0.091 Anki); ablating the
  forgetting feature barely moves it (+0.003 / −0.000 / −0.005). Prediction lives
  in the level.
- *Leg 2 (scheduling = forgetting).* On real Anki logs the FWL scheduling
  competence of **DifficultyPrior** — a pure who/what predictor with the 2nd-best
  prediction AUC (0.645) — is **exactly 0.000**, while forgetting models carry
  positive competence (FSRS +0.024). Scheduling value lives in the slope, which a
  who/what predictor does not have.

Together: the level drives prediction but carries no scheduling value; the
forgetting slope carries the scheduling value but almost no predictive value — the
double dissociation the Mechanism (§4.4) and Prop 3 predict, on real outcomes.
```
