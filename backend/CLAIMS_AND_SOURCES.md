# Claims → Sources (verification checklist)

Two kinds of claims, kept strictly separate:
- **Part A — External/field claims** → literature citations (verified via web search).
- **Part B — Our empirical claims** → our own artifacts (reproduce, don't cite).

Do not let a reviewer mistake a Part-B result for a cited fact, or vice-versa.

---

## Part A — External claims & verified citations

All links below were verified via web search on 2026-07-28.

| # | Claim it supports | Reference | Venue / ID | Link |
|---|---|---|---|---|
| A1 | KT progress is measured by next-answer AUC; standard benchmark | Liu, Liu, Chen, Huang, Tang, Luo. **pyKT** | NeurIPS 2022 D&B; arXiv:2206.11460 | https://arxiv.org/abs/2206.11460 · https://proceedings.neurips.cc/paper_files/paper/2022/hash/75ca2b23d9794f02a92449af65a57556-Abstract-Datasets_and_Benchmarks.html |
| A2 | Deep-KT gains over first DKT are marginal; eval errors inflate AUC | pyKT (Liu 2022) | same | same |
| A3 | Foundational deep-KT; predictor used to select exercises/curricula | Piech et al. **DKT** | NeurIPS 2015; arXiv:1506.05908 | https://arxiv.org/pdf/1506.05908 · https://papers.nips.cc/paper/5654-deep-knowledge-tracing |
| A4 | Flashcard schedulers rely on a recall-prediction model to pick cards | Shu, Balepur, Feng, Boyd-Graber. **KARL** | EMNLP 2024; arXiv:2402.12291 | https://arxiv.org/abs/2402.12291 · https://aclanthology.org/2024.emnlp-main.784/ |
| A5 | Production SRS alternates memory prediction & schedule optimization | Su, Ye, Nie, Cao, Chen. **SSP-MMC-Plus / DSR** | IEEE TKDE 2023, DOI 10.1109/TKDE.2023.3251721; (KDD'22 SSP-MMC) | https://ieeexplore.ieee.org/document/10059206/ · https://dl.acm.org/doi/10.1145/3534678.3539081 |
| A6 | Duolingo schedules via a recall-probability (half-life) model | Settles & Meeder. **HLR** | ACL 2016, pp.1848–1858 | https://aclanthology.org/P16-1174/ · https://research.duolingo.com/papers/settles.acl16.pdf |
| A7 | Optimal-control scheduling driven by a memory model | Tabibian et al. **Memorize** | PNAS 2019, 116(10):3988–3993, DOI 10.1073/pnas.1815156116 | https://www.pnas.org/doi/abs/10.1073/pnas.1815156116 |
| A8 | Attention KT model reporting AUC | Ghosh, Heffernan, Lan. **AKT** | KDD 2020; arXiv:2007.12324 | https://arxiv.org/abs/2007.12324 · https://dl.acm.org/doi/10.1145/3394486.3403282 |
| A9 | Memory-network KT baseline | Zhang, Shi, King, Yeung. **DKVMN** | WWW 2017, pp.765–774, DOI 10.1145/3038912.3052580 | https://dl.acm.org/doi/10.1145/3038912.3052580 · https://dblp.org/rec/conf/www/ZhangSKY17.html |
| A10 | Self-attention KT baseline; +4.43% AUC | Pandey & Karypis. **SAKT** | EDM 2019, pp.384–389; arXiv:1907.06837 | https://arxiv.org/abs/1907.06837 |
| A11 | Classical latent-knowledge model (F2 sim basis) | Corbett & Anderson. **BKT** | User Model. User-Adapt. Interact. 4:253–278, 1994, DOI 10.1007/BF01099821 | https://link.springer.com/article/10.1007/BF01099821 |
| A12 | ACT-R base-level activation, spacing effect (F3 sim basis) | Anderson & Schooler. **Reflections of the Environment in Memory** | Psychological Science 2:396–408, 1991, DOI 10.1111/j.1467-9280.1991.tb00174.x | https://journals.sagepub.com/doi/10.1111/j.1467-9280.1991.tb00174.x |
| A13 | SM-2 / SuperMemo spaced-repetition algorithm | Woźniak & Gorzelańczyk. **Optimization of repetition spacing** | Acta Neurobiol. Exp. 54(1):59–62, 1994; PMID 8023714 | https://www.ncbi.nlm.nih.gov/pubmed/8023714 |
| A14 | KT field-norm is AUC (survey backup) | Abdelrahman, Wang, Nunes. **Knowledge Tracing: A Survey** | ACM Comput. Surv. 55(11) Art.224, 2023, DOI 10.1145/3569576 | https://dl.acm.org/doi/10.1145/3569576 |
| A15 | Transformer KT SOTA on EdNet by AUC | Choi et al. **SAINT** (+ SAINT+ arXiv:2010.12042) | L@S 2020, DOI 10.1145/3386527.3405945; arXiv:2002.07033 | https://arxiv.org/abs/2002.07033 · https://dl.acm.org/doi/10.1145/3386527.3405945 |
| A16 | Leitner box system (classical scheduler) | Leitner. *So lernt man lernen* | 1972 (book) | — (historical; cite book) |
| A17 | Predict-then-optimize: prediction loss ≠ decision regret | Elmachtoub, Grigas. **Smart "Predict, then Optimize"** | Management Science 2022, 68(1):9–26, DOI 10.1287/mnsc.2020.3922 | https://pubsonline.informs.org/doi/10.1287/mnsc.2020.3922 |
| A18 | Task-based end-to-end learning through the optimizer | Donti, Amos, Kolter. **Task-based End-to-End Model Learning in Stochastic Optimization** | NeurIPS 2017; arXiv:1703.04529 | https://arxiv.org/abs/1703.04529 |
| A19 | Decision-focused learning for combinatorial optimization | Wilder, Dilkina, Tambe. **Melding the Data-Decisions Pipeline** | AAAI 2019, 33:1658–1665 | https://ojs.aaai.org/index.php/AAAI/article/view/3982 |
| A20 | DFL survey (foundations, benchmark) | Mandi, Kotary, Berden, Mulamba, Bucarey, Guns, Fioretto. **Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities** | JAIR 2024, 81:1623–1701 | https://www.jair.org/index.php/jair/article/view/15320 |

**Status: A1–A15 verified with links. A16 (Leitner) is a 1972 German book — cite as
historical reference; no DOI.**

---

## Part B — Our empirical claims → artifacts (reproducibility map)

Not citations. Each is reproduced by re-running the named script; numbers live in the
named CSV under `results/`.

| # | Claim (with number) | Script | Artifact |
|---|---|---|---|
| B1 | Anti-correlation ρ = −0.806 (S/D), −0.927 (BKT), −0.927 (ACT-R); perm p ≤ 7e-3 | `run_phase1_gate.py`, `run_phase2b_independent_sim.py`, `run_phase2c_actr_sim.py` | `phase1_gate_correlation_v6.csv`, `phase2b_correlation_v6.csv`, `phase2c_correlation_v6.csv` |
| B2 | Deep best predictors (DKVMN .719/AKT .714/SAKT .672) are worst schedulers | same panel scripts | `phase1_gate_panel_v6.csv`, `phase2{b,c}_*_v6.csv` |
| B3 | Fair-policy control: ρ = −0.73 (p=0.014), +0.18 avg retention lift | `run_phase1_6_fairpolicy.py` | `phase1_6_*_v6.csv` |
| B4 | Time-aware control: DKT-Forget predicts better, schedules worse | `run_phase1_5_timeaware.py` | `phase1_5_*_v6.csv` |
| B5 | who/what/when coefficients (4 datasets); forgetting −0.02→−0.05→−0.37 | `run_mechanism_crossdataset.py` | `mechanism_crossdataset_v6.csv` |
| B6 | Forgetting gradient: tie / prior-wins / forgetting-wins | `fit_memory_model.py`, `fit_duolingo.py`, `fit_anki.py` | `{memory,duolingo,anki}_fit_eval_v6.csv` |
| B7 | Real-log Anki: DifficultyPrior AUC 0.645 → competence 0.000; deconf slope −0.085 | `run_anki_ope.py` | `anki_ope_v6.csv` |
| B8 | Selection bias: raw recall flat 0.872→0.841 while past-recall 0.53→0.91 | `run_anki_ope.py` (diagnostic) | (recomputed for F5) |
| B9 | Stage-2 not viable: DKT on Anki Pred_AUC 0.497 (data-shape mismatch) | `_anki_ope_stage2_probe.py` | probe log |
| B10 | GMT-SRS demoted: 5/10 (BKT), 6/10 (ACT-R) | `run_phase2{b,c}_*.py` | `phase2{b,c}_*_v6.csv` |
| B11 | Learned transfer operator null: +0.007 (ASSISTments), null (Duolingo) | transfer scripts | transfer eval CSVs |
| B12 | ACT-R simulator validated: monotonic forgetting, spaced > massed | `actr_learner.py` sanity check | (inline) |
| B13 | Theory frontier (known-slope synthetic): AUC-optimal slope ≈0.2×true; scheduling gap oracle−AUC +0.28–0.37; ρ(AUC,sched)=−1.0 all seeds; sensitivity: gap widens + slope attenuates toward 0 as Var(m)/Var(c·g) rises | `run_theory_frontier.py` | `theory_frontier_v6.csv`, `theory_frontier_summary_v6.csv`, `theory_frontier_sensitivity_v6.csv`, `f7_theory_frontier.png` |
| B14 | Shortcut ablation (real data): removing who/what drops pred AUC −0.09…−0.26; removing forgetting ≈0; DifficultyPrior AUC 0.645 → sched competence 0.000 | `run_shortcut_ablation.py` (+ `run_anki_ope.py` for leg 2) | `shortcut_ablation_v6.csv`, `anki_ope_v6.csv`, `f8_shortcut_ablation.png` |

---

## Still to add before submission
- Leitner (A16): confirm exact edition/publisher if a formal citation is required.
- Optional: DKT-Forget original reference (Nagatani et al., WWW 2019, "Augmenting
  KT by considering forgetting behavior") for the time-aware control — *to verify*.
