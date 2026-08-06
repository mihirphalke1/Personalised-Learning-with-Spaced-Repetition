#!/usr/bin/env python
"""
Build the two-column paper draft as a .docx (venue-agnostic academic format).

Title / authors / abstract span a single column; the body is two-column. Wide
assets (Figure 1, the master panel) span both columns via continuous section
breaks (the docx analogue of LaTeX figure*). Figures are embedded from
results/final/figures/v6/. Citations are numeric [n] → reference list at the end.

Output: results/final/Prediction_not_Scheduling_v1.docx
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FIG = _BACKEND / "results/final/figures/v6"
OUT = _BACKEND / "results/final/Prediction_not_Scheduling_v1.docx"
COL_W, WIDE_W = Inches(3.25), Inches(6.9)


# ── column / layout helpers ──────────────────────────────────────────────────
def set_columns(section, num, space_twips=360):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sectPr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space_twips))


def new_section(doc, num_cols):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(s, m, Inches(0.7))
    set_columns(s, num_cols)
    return s


def body(doc, text, size=9.5, italic=False, space_after=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text); r.font.size = Pt(size); r.italic = italic
    return p


def heading(doc, text, size=11):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text); r.bold = True; r.font.size = Pt(size)
    return p


def figure(doc, fname, caption, wide=False):
    """Insert a figure. Wide figures span both columns via a 1-col band."""
    if wide:
        new_section(doc, 1)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIG / fname), width=WIDE_W if wide else COL_W)
    c = doc.add_paragraph(); c.paragraph_format.space_after = Pt(6)
    r = c.add_run(caption); r.font.size = Pt(8.5); r.italic = True
    if wide:
        new_section(doc, 2)


def table(doc, headers, rows, wide=False, fontsize=8.5, caption=None):
    if wide:
        new_section(doc, 1)
    if caption:
        cap = doc.add_paragraph(); cap.paragraph_format.space_after = Pt(3)
        rc = cap.add_run(caption); rc.font.size = Pt(8.5); rc.italic = True
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]; cell.paragraphs[0].clear()
        run = cell.paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(fontsize)
    for row in rows:
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].paragraphs[0].clear()
            run = cells[j].paragraphs[0].add_run(str(v)); run.font.size = Pt(fontsize)
    if wide:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
        new_section(doc, 2)


# ── build ────────────────────────────────────────────────────────────────────
def build():
    doc = Document()
    s0 = doc.sections[0]
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(s0, m, Inches(0.7))
    normal = doc.styles["Normal"]; normal.font.name = "Calibri"; normal.font.size = Pt(9.5)

    # Title block (single column)
    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Prediction ≠ Scheduling: Why Better Knowledge-Tracing Models "
                  "Make Worse Spaced-Repetition Schedulers")
    r.bold = True; r.font.size = Pt(16)
    a = doc.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ra = a.add_run("Author(s), affiliation(s), contact (placeholder)"); ra.font.size = Pt(10); ra.italic = True

    hb = doc.add_paragraph(); hb.paragraph_format.space_before = Pt(4)
    rb = hb.add_run("Abstract"); rb.bold = True; rb.font.size = Pt(10.5)
    body(doc, ABSTRACT, size=9.5)
    ik = doc.add_paragraph()
    rk = ik.add_run("Keywords: "); rk.bold = True; rk.font.size = Pt(9)
    ik.add_run("knowledge tracing; spaced repetition; scheduling; evaluation; "
               "forgetting; simulator circularity").font.size = Pt(9)

    # Two-column body
    new_section(doc, 2)

    heading(doc, "1. Introduction")
    for para in INTRO:
        body(doc, para)

    heading(doc, "2. Related Work")
    for para in RELATED:
        body(doc, para)

    heading(doc, "3. Problem Formulation and Setup")
    for para in SETUP:
        body(doc, para)

    heading(doc, "4. Why Prediction and Scheduling Decouple")
    for para in THEORY_A:
        body(doc, para)
    figure(doc, "f7_theory_frontier.png",
           "Figure 1: The decoupling on synthetic data with a known forgetting "
           "slope. Left: prediction AUC (blue) peaks at a slope well below the truth "
           "and then falls, while scheduling quality (red) keeps rising toward the "
           "true slope. Center: the frontier; the AUC-selected model schedules far "
           "worse than the slope-correct oracle (the +0.282 gap shown is at this "
           "run's variance ratio; the 0.31 below is the peak across the sweep). "
           "Right: a sensitivity sweep over the "
           "level/slope variance ratio; as the level dominates (the empirical "
           "regime, shaded) the AUC-optimal slope attenuates toward zero and the "
           "scheduling gap widens, and the two realign only when forgetting "
           "dominates. The attenuation ratio is monotone across the sweep; the gap "
           "peaks near 0.31 and eases slightly at extreme level spread, where some "
           "items fall below the recall target and cap the achievable gap. We plot "
           "the raw output.", wide=True)
    for para in THEORY_B:
        body(doc, para)
    figure(doc, "f8_shortcut_ablation.png",
           "Figure 2: Double dissociation on real data. Left: removing who/what "
           "craters prediction AUC while removing forgetting does not. Right: a pure "
           "who/what predictor (DifficultyPrior, second-best AUC) adds zero "
           "de-confounded scheduling competence on real Anki logs.", wide=True)

    heading(doc, "5. Results")

    heading(doc, "5.1 Recall-prediction accuracy anti-correlates with scheduling quality", 10)
    body(doc, RES_ANTI[0])
    figure(doc, "f1_anticorrelation.png",
           "Figure 3: Prediction ≠ scheduling. Across ten recall-estimating "
           "methods, held-out prediction AUC (x) anti-correlates with scheduling "
           "retention (y) under three independent simulator families "
           "(ρ = −0.81 / −0.93 / −0.93). The best predictors "
           "(DKVMN, AKT, SAKT) are the worst schedulers.", wide=True)
    table(doc, ["Simulator family / control", "Physics", "Spearman ρ", "perm. p"],
          [["F1 Stability/Difficulty", "single-trace exponential", "−0.806", "0.007"],
           ["F2 BKT", "discrete knowledge + geometric", "−0.927", "0.0003"],
           ["F3 ACT-R", "multi-trace power-law", "−0.927", "0.0003"],
           ["Fair-policy control (F1)", "deep models given the spacing rule", "−0.73", "0.014"]],
          caption="Table 1: Prediction-scheduling rank correlation across ten methods under "
                  "three independent simulator families, and under the fair-policy control that "
                  "gives every predictor the same spacing rule. The fair-policy −0.73 is our "
                  "conservative headline.")
    for para in RES_ANTI[1:]:
        body(doc, para)

    heading(doc, "5.2 Prediction is a who/what problem, not a when problem", 10)
    body(doc, RES_MECH[0])
    figure(doc, "f2_mechanism.png",
           "Figure 4: Standardized who/what/when decomposition. Item difficulty "
           "and learner ability dominate recall on every dataset; the forgetting "
           "coefficient is small and grows only where a scheduler spaced reviews.")
    table(doc, ["Dataset", "difficulty (what)", "ability (who)", "forgetting (when)"],
          [["ASSISTments", "0.42", "0.64", "−0.02"],
           ["Duolingo", "0.29", "0.50", "−0.05"],
           ["Anki", "1.36", "0.08", "−0.37"]],
          caption="Table 2: Standardized who/what/when logistic coefficients on the three "
                  "item-repeat datasets. Difficulty and ability dominate; the forgetting "
                  "coefficient is small and grows only where a scheduler spaced reviews.")
    body(doc, RES_MECH[1])

    heading(doc, "5.3 Forgetting is usable only where a scheduler created it", 10)
    body(doc, RES_GRAD[0])
    figure(doc, "f3_gradient.png",
           "Figure 5: The forgetting gradient. A forgetting model beats a "
           "difficulty prior only on scheduler-spaced data (Anki), ties on "
           "synthetic-timestamp data, and loses on massed practice (Duolingo).")
    table(doc, ["Dataset", "review pattern", "forgetting", "prior", "winner"],
          [["ASSISTments", "arbitrary", "0.627", "0.626", "≈ tie"],
           ["Duolingo", "massed", "0.537", "0.626", "prior"],
           ["Anki", "scheduler-spaced", "0.673", "0.613", "forgetting"]],
          caption="Table 3: A fitted forgetting model vs a difficulty prior at predicting "
                  "held-out recall (AUC). Forgetting wins only on scheduler-spaced Anki.")
    body(doc, RES_GRAD[1])

    heading(doc, "5.4 The direction holds on real logs, with no simulator", 10)
    for para in RES_REAL:
        body(doc, para)
    figure(doc, "f5_selection_bias.png",
           "Figure 6: Why raw logs hide scheduling. Realized recall is ~flat as "
           "the interval grows only because the scheduler gave long intervals to "
           "strong cards (rising red line); de-confounding recovers a negative "
           "forgetting slope (−0.085).")
    figure(doc, "f4_reallog_competence.png",
           "Figure 7: Real-log scheduling competence on 298k Anki reviews. A "
           "time-blind but strong predictor (DifficultyPrior, AUC 0.645) has "
           "no measurable de-confounded scheduling competence, which is the "
           "main claim shown on real outcomes.")

    heading(doc, "5.5 What does not work (honest ledger)", 10)
    body(doc, RES_LEDGER)

    heading(doc, "6. Discussion and Implications")
    for para in DISCUSSION:
        body(doc, para)

    heading(doc, "7. Limitations")
    body(doc, LIMITATIONS)

    heading(doc, "8. Conclusion")
    body(doc, CONCLUSION)

    heading(doc, "References")
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
        p.add_run(f"[{i}] ").bold = True
        p.add_run(ref).font.size = Pt(8)

    doc.save(str(OUT))
    print(f"saved -> {OUT}")


# ── prose (numeric cites map to REFERENCES) ──────────────────────────────────
ABSTRACT = (
    "Knowledge tracing (KT), the task of predicting whether a learner will "
    "correctly recall an item, is a large machine-learning subfield. Its progress "
    "is measured almost entirely by the accuracy (AUC) of next-answer prediction "
    "on standardized benchmarks [1, 2, 3], and that accuracy is increasingly "
    "proposed as the engine for adaptive instruction and review scheduling [1, 6, "
    "5]. We show the two do not go together. We rank ten recall-estimating "
    "methods, from classical spaced-repetition schedulers (SM-2, Leitner, HLR, "
    "FSRS) to deep KT models (DKT, DKVMN, SAKT, AKT), on both axes. Prediction "
    "accuracy anti-correlates with scheduling quality: Spearman ρ falls between "
    "−0.81 and −0.93 (permutation p ≤ 7×10⁻³) under three independent simulator "
    "families (continuous stability and difficulty, Bayesian Knowledge Tracing, "
    "and ACT-R base-level activation), none of which shares the schedulers' own "
    "assumptions. Under a conservative control that gives every predictor the same "
    "spacing rule, so the effect is not an artifact of a naive scheduling policy, "
    "the correlation is weaker but still negative at ρ = −0.73; we report that "
    "fair-policy number as the headline and the −0.81 to −0.93 range as the naive "
    "panel. The same direction appears on 298k real Anki reviews with no "
    "simulator: a strong but time-blind recall predictor (held-out AUC 0.645) has "
    "no measurable scheduling value once card state is controlled. The reason is "
    "that recall is mostly about who the learner is (ability) and what the item is "
    "(difficulty), while the signal scheduling needs, namely how fast a specific "
    "item is being forgotten, is small in observational data and grows only after "
    "a scheduler has spaced reviews near the forgetting threshold. A standardized "
    "decomposition across four datasets shows this directly. We also report the "
    "methods that failed. A graph-memory scheduler of our own and a learned "
    "transfer operator both lose their tests, which rules out the reply that a "
    "better model would close the gap. We explain the effect with a simple theory: "
    "recall splits into a time-invariant level (ability and difficulty) that "
    "prediction rewards and a forgetting slope that scheduling needs, and under a "
    "competent logging policy that slope is attenuated in the data and its magnitude "
    "is not even identifiable. Our contributions are therefore not an algorithm but "
    "a theoretical account of the decoupling and a de-confounded scheduling-competence "
    "metric, with a scheduler-centric evaluation protocol as a secondary, practical "
    "output. The number the field optimizes is only weakly, and often inversely, "
    "related to what scheduling requires."
)

INTRO = [
    "Spaced repetition is one of the best-established findings in the study of "
    "learning, and it runs software that hundreds of millions of people use, from "
    "Duolingo's vocabulary review [4] to the FSRS scheduler in the Anki flashcard "
    "ecosystem [5]. Knowledge tracing (KT) has grown up alongside it as a major "
    "machine-learning subfield: deep sequence models that estimate a learner's "
    "hidden knowledge and predict the next answer [1, 8, 9, 2].",
    "Both communities are built around one quantity, the probability that a "
    "learner recalls an item, and one quiet assumption: that estimating this "
    "probability more accurately will produce better scheduling. The assumption is "
    "not a straw man. It is written into how the field measures progress and into "
    "systems that are already deployed. The KT scoreboard is prediction accuracy. "
    "The standard benchmark, pyKT, ranks ten deep KT models purely by next-answer "
    "AUC across seven datasets [3], and every model paper we cite reports AUC as "
    "its headline number [1, 2, 8, 9, 14]. That accuracy is then handed to the "
    "scheduler. The original DKT paper uses the predictor to choose the next "
    "exercise [1]. KARL states the pipeline directly, that flashcard schedulers "
    "rely on a student model to predict what a learner knows so they can pick "
    "which card to show next, and then deploys the higher-AUC model to schedule "
    "[6]. MaiMemo's production scheduler alternates memory prediction and schedule "
    "optimization [5]. Duolingo's scheduler is itself a recall-probability model "
    "[4], as is the optimal-control formulation of Tabibian et al. [7].",
    "So the claim that better recall prediction gives better scheduling is the "
    "working principle of top-venue benchmarks and of systems with very large user "
    "bases. If it is wrong, a great deal of effort goes into improving a number "
    "that is only loosely tied to the outcome it is meant to serve. The field has "
    "already noticed something adjacent: pyKT reports that many deep KT models "
    "improve only marginally over the first one, and that common evaluation "
    "mistakes inflate AUC [3].",
    "We rank the ten methods on two axes, prediction accuracy (held-out AUC) and "
    "scheduling quality (retention), and find a strong negative relationship. The "
    "best predictors are the worst schedulers. The effect is not a quirk of one "
    "simulator, because it holds across three different theories of memory, and it "
    "is not confined to simulation, because its direction also shows up in real "
    "logs. Prediction and scheduling need different information. Prediction is "
    "carried by who and what, stable properties that a strong model learns easily, "
    "while scheduling needs when, the forgetting curve of a particular item, which "
    "barely appears in observational data and which a high-accuracy model can "
    "ignore without penalty. Our contributions are, first, a theory of why the two "
    "come apart: recall splits into a level (who and what) that prediction rewards "
    "and a forgetting slope (when) that scheduling needs, and we prove that under a "
    "competent, deterministic logging policy the slope is not identifiable from the "
    "logs (Proposition 2), which makes the decoupling structural rather than a "
    "modelling artifact. Second, the empirical anti-correlation itself, robust "
    "across three independent simulator families and two controls, with a "
    "who/what/when decomposition on four datasets and a real-log confirmation that "
    "uses no simulator. Third, a de-confounded scheduling-competence metric that "
    "certifies scheduling value prediction AUC cannot, with a scheduler-centric "
    "evaluation protocol as a secondary, practical output. We also report an honest "
    "ledger of what did not work, which closes off the reply that a better model "
    "would fix things. This is an analysis paper: its point is to correct a common "
    "assumption, explain why it must fail, and argue for evaluating schedulers on "
    "scheduling, in worlds that do not share their assumptions.",
]

RELATED = [
    "Knowledge tracing is a deep sequence "
    "modeling enterprise measured, almost without exception, by the AUC of "
    "next-answer prediction. DKT recast the latent-skill problem as an RNN [1]; a "
    "decade of refinement followed with memory networks (DKVMN [8]), self-attention "
    "(SAKT [9]), context-aware attention with an explicit decay term (AKT [2]), and "
    "Transformers (SAINT [14]), and a survey confirms AUC as the organizing metric "
    "[13]. Three limitations matter here. The benchmark quantity is a time-agnostic "
    "level prediction, not a forgetting trajectory; the gains are contested, since "
    "pyKT finds many models barely beat the first once evaluation leakage is removed "
    "and that common errors inflate AUC [3]; and, crucially, none of these works "
    "evaluates its model as a scheduler. They establish accuracy and stop.",
    "The spaced-repetition and memory-modeling lineage is explicitly temporal. "
    "Heuristics grow intervals with successful recalls (Leitner [15], SM-2 [12]); "
    "learned memory models fit a forgetting curve, from Half-Life Regression at "
    "Duolingo [4] to the DSR and FSRS family behind Anki [5], with an "
    "optimal-control treatment in Tabibian et al. [7] and cognitive accounts in BKT "
    "[10] and ACT-R [11]. The under-appreciated point is why these schedule well: "
    "they are forgetting models whose predictions are derivatives with respect to "
    "time. They succeed not by predicting next-answer accuracy well (SM-2, Leitner, "
    "and KARL are among the weakest predictors in our panel yet among the best "
    "schedulers) but by estimating the slope of forgetting. This community also "
    "evaluates inside its own memory model, which invites circularity.",
    "A smaller literature bridges the two communities, and every "
    "bridge assumes the equivalence we test. DKT uses its predictor to select the "
    "next exercise [1]; KARL states the pipeline outright and deploys the "
    "higher-AUC model to schedule [6]; MaiMemo alternates prediction and schedule "
    "optimization [5]; Duolingo's scheduler is a recall-probability model [4]. None "
    "tests the assumption: they validate the predictor and then assume, or show only "
    "in a model-consistent setting, that the better predictor schedules better. They "
    "import a time-agnostic notion of prediction as the scheduling engine, exactly "
    "the conflation we isolate.",
    "A reflective sub-literature makes prediction "
    "more honest (pyKT's leakage-safe protocol [3]; calibration [6]) but stays "
    "within the prediction task, never asking whether that task is the right one for "
    "scheduling. Counterfactual and off-policy evaluation would address the "
    "selection bias in logged intervals, but their use in spaced repetition is "
    "sparse, in part because near-deterministic logging policies break "
    "importance-sampling estimators.",
    "Decision-focused learning and predict-then-optimize. A line of work in machine "
    "learning and operations research studies exactly the phenomenon we find: "
    "training a model to minimize prediction error does not minimize the cost of the "
    "decision that uses it. The smart predict-then-optimize framework formalizes the "
    "decision regret of a predictive model [16]; task-based end-to-end learning "
    "trains the predictor through the downstream optimizer [17]; and decision-focused "
    "learning develops this for combinatorial and constrained problems [18, 19]. Our "
    "result is an instance of this gap in a domain where it has not been named: "
    "recall prediction is the predictive model, review scheduling is the downstream "
    "optimization, and the two objectives are decoupled (the slope scheduling needs "
    "is not identifiable from the logs) and, we argue, often negatively related.",
    "No prior work separates the two axes and measures them independently, "
    "controls simulator circularity with independent memory families, establishes "
    "the decoupling as structural rather than a fixable modeling deficiency, or "
    "offers a scheduler-centric, de-confounded evaluation. Both communities optimize "
    "and report the level of recall probability, while scheduling depends on its "
    "time-derivative; the literature never measured the two separately, so it never "
    "noticed they pull apart. That is the gap we close.",
]

SETUP = [
    "We evaluate on two axes. For prediction we measure held-out recall AUC on real interaction "
    "logs, using past-only (leakage-safe) features and per-learner chronological "
    "80/20 splits. For scheduling we measure final retention when a method chooses "
    "reviews for a simulated learner over an episode, and we add a real-log "
    "competence metric in Section 4.4.",
    "Our pre-registered panel has ten methods. The classical and algorithmic side "
    "is SM-2 [12], Leitner [15], HLR [4], FSRS/DSR [5], and KARL [6]. The deep KT "
    "side is DKT [1], DKVMN [8], SAKT [9], and AKT [2]. We also include a "
    "graph-memory scheduler of our own, GMT-SRS (Section 4.5). The datasets are "
    "ASSISTments (skill-tagged math), Duolingo (2.24M reviews with real timestamps "
    "[4]), Anki (real timestamps, scheduler-spaced flashcards), and EdNet (11.8M "
    "interactions, for breadth).",
    "We measure scheduling under three independent simulator families. A scheduler tested in a world that "
    "shares its own memory assumptions is grading its own homework, so we measure "
    "scheduling in three worlds with different physics. F1 uses continuous "
    "stability and difficulty with single-trace exponential forgetting. F2 is "
    "Bayesian Knowledge Tracing, with discrete knowledge and geometric per-day "
    "decay [10]. F3 is ACT-R, with multi-trace base-level activation, power-law "
    "decay, and a spacing effect that emerges on its own [11]. None of the three "
    "matches any scheduler's belief, including FSRS's single-stability power law.",
]

THEORY_A = [
    "We adopt the recall model that our strong schedulers (HLR, FSRS, DSR) already "
    "assume, so the theory speaks the field's language. For a learner and item at "
    "elapsed gap t, the log-odds of recall are logit p(t) = m − c·g(t), where the "
    "level m = ability − difficulty is time-invariant (the who and the what), g is a "
    "monotone forgetting kernel, and the per-item slope c is the forgetting rate "
    "(the when). Prediction is a question about the level; scheduling is a question "
    "about the slope. A threshold scheduler picks the gap that keeps recall at a "
    "target, which depends on c and not on the level except through a shift. This is "
    "a predict-then-optimize problem [16, 18]: the training objective (recall AUC) "
    "and the decision objective (scheduling regret) are different losses, and a "
    "predictor optimal for one need not be optimal for the other [16, 17]. Our "
    "results make that gap precise for spaced repetition: we prove the two "
    "objectives are decoupled and argue, through a selection-bias mechanism, that "
    "they are often negatively related.",
    "Prediction is dominated by the level (who and what). When the level varies far "
    "more than the forgetting term across the data, which our decomposition shows it "
    "does, a predictor that estimates the level well and ignores forgetting attains "
    "an AUC within a small gap of the optimum. The AUC objective therefore assigns "
    "almost no reward to estimating the slope, which is why the strongest predictors "
    "can be time-blind and still win.",
    "Observational data biases the slope toward zero. Under any competent logging "
    "policy, one that gives stronger cards longer gaps, the slope estimated from "
    "observed recall is pulled toward zero and can even flip sign. Fitting the data "
    "better does not fix this; it entrenches it. This is the flat "
    "recall-versus-interval curve we see on Anki, which turns negative only after "
    "the card state is de-confounded.",
    "Proposition 1 (regret identity). Suppose a threshold scheduler knows the level "
    "and believes the slope is ĉ. Then the recall it achieves satisfies "
    "logit p_achieved = logit r* + (m − logit r*)(1 − c/ĉ), so with the level known "
    "the scheduling error is governed entirely by the slope ratio c/ĉ, a quantity "
    "the prediction objective (AUC) does not constrain. Proof: the threshold policy "
    "sets the gap so that m − ĉ·g(t) = logit r*; substituting that g(t) into the "
    "true recall m − c·g(t) gives the identity. It follows that the AUC-optimal and "
    "the regret-optimal predictor need not coincide: prediction and scheduling are "
    "decoupled. This much we prove.",
    "Decoupling alone does not fix the sign of the relationship; the negative "
    "direction comes from the selection bias. A competent scheduler gives long "
    "intervals to strong cards, so in the logs the interval is confounded with card "
    "strength and the observational fit of the forgetting slope is biased toward "
    "zero. A model that fits the confounded observational data better therefore "
    "learns a more attenuated slope, ĉ below the truth c; and by the identity a "
    "too-small ĉ makes the scheduled gap too long, so the model over-spaces and "
    "near-threshold items lapse. That is a stated causal route from higher "
    "observational AUC to worse scheduling, not merely an observed correlation. We "
    "prove the decoupling; the negative sign we argue from this selection-bias "
    "mechanism and exhibit on synthetic ground truth (Figure 1), and we do not claim "
    "it holds in every regime.",
    "Proposition 2 (non-identifiability of the slope). Assume the level m is an "
    "unrestricted function of card state, the conservative case, since its true "
    "functional form is unknown. Under a deterministic logging policy, where the "
    "review interval is a function of card state, the forgetting slope is then not "
    "identified from the observational likelihood. Proof: if the interval t is a "
    "fixed function of state s, then g(t) is itself a function of s, so for any "
    "alternative slope c′ the level can be redefined as m′(s) = m(s) − (c − c′)·g(t), "
    "which leaves the predicted recall m − c·g(t) unchanged at every state; the whole "
    "one-parameter family of slopes fits the logs identically, so no amount of data "
    "selects c. The absorption step needs the level to be able to represent g(t): if "
    "m is restricted to a class that cannot (say, linear in a few features), c is "
    "partially identified, but only through that functional-form restriction, which "
    "is fragile, so we do not rely on it. Only exogenous interval variation, "
    "Var(g(t) | s) > 0, breaks the collinearity and identifies the slope. Real "
    "schedulers are near-deterministic and some add interval jitter, so this variance "
    "is small but positive: the slope is then weakly identified with a high-variance "
    "estimate, which is exactly why our real-log scheduling-competence metric is a "
    "floor on scheduling value rather than a measurement. The magnitude of scheduling "
    "value needs interventional interval variation or a simulator with a known slope, "
    "while its direction is still recoverable wherever residual interval variation "
    "exists, which is why forgetting becomes estimable only where a scheduler injected "
    "spacing (Anki) and not where it did not (Duolingo).",
]

THEORY_B = [
    "The theory makes testable predictions, which we confirm two ways. On synthetic "
    "data where we set the ground-truth slope, we hold a level estimate fixed and "
    "sweep the believed slope (Figure 1). Prediction AUC peaks at a slope one-fifth "
    "of the truth (the attenuation above) and then falls, while scheduling quality "
    "keeps rising toward the true slope; the predictor a practitioner would pick by "
    "AUC schedules far worse than the slope-correct oracle, and crossing from one to "
    "the other costs almost no AUC. Along the swept slope the two move monotonically "
    "in opposite directions in every random seed; this is a one-dimensional tradeoff "
    "over the believed slope, not the multi-method panel correlation of Section 5.",
    "On real data we show the same split as a double dissociation (Figure 2). "
    "Removing the who-and-what features from a held-out predictor craters its AUC "
    "(by 0.09 to 0.26 across datasets), while removing the forgetting feature barely "
    "moves it. Conversely, on real Anki logs a strong but time-blind predictor "
    "(DifficultyPrior, second-best AUC) adds exactly zero de-confounded scheduling "
    "competence, while forgetting models add a positive amount. The level carries "
    "prediction but no scheduling value; the slope carries the scheduling value but "
    "almost no prediction value. A note on rigor: the non-identifiability result "
    "above is exact under its stated assumptions, whereas the separation of "
    "prediction and scheduling is stylized and first-order under the logistic "
    "level-plus-forgetting model, and the negative slope of the relationship is a "
    "mechanism we illustrate on the synthetic ground truth of Figure 1 rather than "
    "prove in general.",
]

RES_ANTI = [
    "Ranking the ten methods by prediction AUC against scheduling retention gives "
    "a strong negative relationship in every simulator family (Figure 3, Table 1). "
    "The best predictors, DKVMN (AUC 0.719), AKT (0.714), and SAKT (0.672), are "
    "the worst schedulers. The weakest predictors, KARL (0.526), Leitner (0.579), "
    "and SM-2 (0.582), are the best schedulers.",
    "The relationship stays near ρ = −0.93 across three different theories of "
    "memory, none of which is a scheduler's own belief, so it is not an artifact "
    "of the world matching the model. The ACT-R traces show how it happens. The "
    "deep models keep the learner answering correctly during the session (0.85 to "
    "0.92) by re-showing items the learner already knows, but final retention "
    "falls (0.36 to 0.55) because the items about to be forgotten are left alone.",
    "We run two controls. First, a time-aware deep KT model (DKT-Forget) predicts better "
    "than plain DKT but schedules worse, so simply giving the model a clock does "
    "not fix scheduling. Second, when every deep model is given the same spacing "
    "rule, retention rises by about 0.18 on average, which shows the naive "
    "lowest-probability rule was holding them back, yet the anti-correlation "
    "survives at ρ = −0.73 (p = 0.014). We treat that fair-policy number as the "
    "conservative headline.",
]

RES_MECH = [
    "The same standardized logistic decomposition on the three item-repeat "
    "datasets (Figure 4, Table 2) shows that difficulty and ability dominate "
    "everywhere. The forgetting coefficient is small, but it grows about "
    "eighteen-fold across the gradient, from −0.02 to −0.37, and is largest "
    "where the scheduler placed reviews near the forgetting threshold "
    "(Anki).",
    "EdNet (11.8M interactions) is consistent with the who and what half on a fourth "
    "domain, with difficulty and ability dominating; because it is single-exposure "
    "(only 14 percent of items repeat) it does not test the forgetting half, so we "
    "report it as consistent rather than as a fourth row of Table 2. The signal that "
    "deep KT is good at is largely separate from the signal scheduling needs.",
]

RES_GRAD = [
    "Does a forgetting model beat a plain difficulty prior at predicting held-out "
    "recall (Figure 5, Table 3)? What decides the answer is not whether the "
    "timestamps are real or synthetic. It is whether the reviews were spaced near "
    "the forgetting threshold.",
    "You need scheduling to see forgetting, and forgetting to schedule. Recall "
    "prediction from observational data is nearly blind to what scheduling needs.",
]

RES_REAL = [
    "The obvious objection is that scheduling is measured in simulation. On 298k "
    "real Anki reviews we check the direction directly. The raw "
    "recall-versus-interval curve is almost flat, from 0.872 below one day to "
    "0.841 past ninety days, but only because the scheduler gave the long "
    "intervals to strong cards, whose mean past-recall rises from 0.53 to 0.91 "
    "across the same buckets (Figure 6). Scheduling quality cannot be read off the "
    "raw logs.",
    "With method-agnostic, history-only card-state features, we residualize both "
    "the outcome and the interval on card state (Frisch-Waugh-Lovell). The "
    "residual forgetting slope is then negative (−0.085), which recovers the curve "
    "the selection bias had hidden. Each method's scheduling competence is the "
    "held-out AUC that its prediction adds beyond card state. A deliberately "
    "time-blind but strong predictor (DifficultyPrior, AUC 0.645, the second-best "
    "predictor) adds nothing (Figure 7): a good recall predictor with no "
    "scheduling value, on fully real outcomes. The numbers are small because a "
    "competent scheduler flattens the forgetting signal in its own logs. That "
    "limit is itself the reason the size of the scheduling gap still needs "
    "simulation even though the direction does not.",
]

RES_LEDGER = (
    "Our own graph-memory scheduler (GMT-SRS) wins only in the simulator that "
    "shares its physics (F1). In the independent worlds it ranks 5th of 10 (BKT) "
    "and 6th of 10 (ACT-R), behind SM-2, Leitner, FSRS, KARL, and HLR, so we "
    "withdraw its apparent advantage. A learned transfer operator carries almost "
    "no signal (+0.007 AUC on ASSISTments, and nothing on Duolingo). Fitting the "
    "forgetting model helps only on scheduler-spaced Anki. These failures answer "
    "the obvious rebuttal. The anti-correlation is structural, and it is not a "
    "sign that we needed a better model."
)

DISCUSSION = [
    "The assumption is real and it carries weight. The field scores KT by "
    "next-answer AUC [3, 1, 2] and treats that accuracy as the raw material for "
    "scheduling [1, 6, 5, 4, 7]. One distinction matters. HLR and FSRS schedule "
    "well because they predict recall as a function of elapsed time; they are "
    "forgetting models. The risk comes from importing the deep-KT notion of "
    "prediction, which is time-agnostic next-answer AUC, and using it as the "
    "scheduling engine. Our DKT-Forget control shows that even attaching time to a "
    "deep KT model does not fix this.",
    "Our main methodological contribution is a de-confounded metric, scheduling "
    "competence (SC): the held-out AUC that a method's recall estimate adds beyond "
    "history-only card state, computed with a Frisch-Waugh-Lovell residualization on "
    "real logs. A time-blind predictor scores zero by construction, which our "
    "DifficultyPrior realizes, so SC certifies scheduling value that prediction AUC "
    "cannot. SC has an honest limitation that follows from our own identifiability "
    "result: on logs produced by a competent, near-deterministic scheduler the "
    "interval signal is flattened, so SC is small and has low statistical power "
    "precisely where scheduling is already good. It is therefore a conservative, "
    "direction-not-magnitude diagnostic, most discriminating on logs with some "
    "interval exploration or partial scheduling, and it should be read as a floor on "
    "scheduling value rather than a full measurement. As a secondary, practical "
    "contribution we package the controls that made our result robust into a "
    "scheduler-centric evaluation protocol: report prediction and scheduling "
    "separately; evaluate under at least two independent memory families different "
    "from every scheduler's own belief; include the fair-policy and time-aware "
    "controls; and confirm direction on real logs with SC while stating the "
    "identifiability limit. Together with the theory of Section 4, these turn the "
    "observation into something the community can use: a reason the anti-correlation "
    "holds, a metric to detect it, and a checklist to evaluate around it.",
]

LIMITATIONS = (
    "The size of the scheduling gap is measured in simulation, though its direction "
    "is not. This is a consequence of the identifiability result in Section 4, not "
    "only a shortage of data: under a competent, near-deterministic logging policy "
    "the forgetting slope's magnitude is not identified from logs, so more real data "
    "would not settle it, and simulation with a known slope is the principled way to "
    "recover magnitude. A well-scheduled log flattens the forgetting signal. Our "
    "simulator-free direction check also rests on a single scheduler-spaced real log "
    "(Anki), because forgetting is only visible where a scheduler spaced reviews "
    "(Section 4); the natural second real-log test is the public FSRS benchmark "
    "(thousands of real, scheduler-spaced Anki collections), and running the same "
    "de-confounded competence analysis there is the clearest way to move this claim "
    "from one real log to two. Anki also "
    "cannot test concept-graph "
    "transfer, since flashcards have no graph. ASSISTments timestamps are "
    "synthetic, the Anki forgetting alarm is moderate, and the BKT world is "
    "deliberately hard, which compresses its retention range, so the ranking "
    "rather than the absolute retention is the reliable quantity. Deep KT models "
    "could not be placed fairly on the real-Anki prediction axis, because per-user "
    "sparse items push their AUC close to chance, so the ten-method scatter stays "
    "a simulation result whose direction is confirmed on real logs."
)

CONCLUSION = (
    "Predicting recall and scheduling reviews are different skills that trade off "
    "against each other. Across three independent memory simulators, four "
    "datasets, and real logs, the recall-prediction accuracy that the KT field "
    "optimizes is only weakly, and often inversely, related to scheduling quality, "
    "because prediction is a who-and-what problem while scheduling is a when "
    "problem. We recommend evaluating schedulers on scheduling, in worlds that do "
    "not share their assumptions, and treating time as a first-class part of the "
    "model."
)

REFERENCES = [
    "C. Piech, J. Bassen, J. Huang, S. Ganguli, M. Sahami, L. Guibas, J. "
    "Sohl-Dickstein. Deep Knowledge Tracing. NeurIPS 2015. arXiv:1506.05908.",
    "A. Ghosh, N. Heffernan, A. Lan. Context-Aware Attentive Knowledge Tracing "
    "(AKT). KDD 2020. doi:10.1145/3394486.3403282. arXiv:2007.12324.",
    "Z. Liu, Q. Liu, J. Chen, S. Huang, J. Tang, W. Luo. pyKT: A Python Library "
    "to Benchmark Deep Learning based Knowledge Tracing Models. NeurIPS 2022 "
    "(Datasets & Benchmarks). arXiv:2206.11460.",
    "B. Settles, B. Meeder. A Trainable Spaced Repetition Model for Language "
    "Learning (Half-Life Regression). ACL 2016, pp. 1848-1858.",
    "J. Su, J. Ye, L. Nie, Y. Cao, Y. Chen. Optimizing Spaced Repetition Schedule "
    "by Capturing the Dynamics of Memory (SSP-MMC-Plus / DSR). IEEE TKDE 2023. "
    "doi:10.1109/TKDE.2023.3251721. (See also KDD 2022, SSP-MMC.)",
    "M. Shu, N. Balepur, S. Feng, J. Boyd-Graber. KARL: Knowledge-Aware Retrieval "
    "and Representations aid Retention and Learning in Students. EMNLP 2024. "
    "arXiv:2402.12291.",
    "B. Tabibian, U. Upadhyay, A. De, A. Zarezade, B. Schölkopf, M. "
    "Gomez-Rodriguez. Enhancing human learning via spaced repetition "
    "optimization. PNAS 2019, 116(10):3988-3993. doi:10.1073/pnas.1815156116.",
    "J. Zhang, X. Shi, I. King, D.-Y. Yeung. Dynamic Key-Value Memory Networks "
    "for Knowledge Tracing (DKVMN). WWW 2017, pp. 765-774. "
    "doi:10.1145/3038912.3052580.",
    "S. Pandey, G. Karypis. A Self-Attentive model for Knowledge Tracing (SAKT). "
    "EDM 2019, pp. 384-389. arXiv:1907.06837.",
    "A. T. Corbett, J. R. Anderson. Knowledge Tracing: Modeling the Acquisition "
    "of Procedural Knowledge (BKT). User Modeling and User-Adapted Interaction "
    "4:253-278, 1994. doi:10.1007/BF01099821.",
    "J. R. Anderson, L. J. Schooler. Reflections of the Environment in Memory "
    "(ACT-R base-level activation). Psychological Science 2:396-408, 1991. "
    "doi:10.1111/j.1467-9280.1991.tb00174.x.",
    "P. A. Woźniak, E. J. Gorzelańczyk. Optimization of repetition "
    "spacing in the practice of learning (SuperMemo SM-2). Acta Neurobiologiae "
    "Experimentalis 54(1):59-62, 1994. PMID 8023714.",
    "G. Abdelrahman, Q. Wang, B. Nunes. Knowledge Tracing: A Survey. ACM "
    "Computing Surveys 55(11), Article 224, 2023. doi:10.1145/3569576.",
    "Y. Choi et al. Towards an Appropriate Query, Key, and Value Computation for "
    "Knowledge Tracing (SAINT). Learning @ Scale 2020. "
    "doi:10.1145/3386527.3405945. arXiv:2002.07033.",
    "S. Leitner. So lernt man lernen (box system). Freiburg: Herder, 1972.",
    "A. N. Elmachtoub, P. Grigas. Smart \"Predict, then Optimize\". Management "
    "Science 2022, 68(1):9-26. doi:10.1287/mnsc.2020.3922.",
    "P. Donti, B. Amos, J. Z. Kolter. Task-based End-to-End Model Learning in "
    "Stochastic Optimization. NeurIPS 2017.",
    "B. Wilder, B. Dilkina, M. Tambe. Melding the Data-Decisions Pipeline: "
    "Decision-Focused Learning for Combinatorial Optimization. AAAI 2019, "
    "33:1658-1665.",
    "J. Mandi, J. Kotary, S. Berden, M. Mulamba, V. Bucarey, T. Guns, F. Fioretto. "
    "Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future "
    "Opportunities. Journal of Artificial Intelligence Research 2024, 81:1623-1701.",
]

if __name__ == "__main__":
    build()
