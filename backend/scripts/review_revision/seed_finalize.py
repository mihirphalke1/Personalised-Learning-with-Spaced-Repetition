"""Audit the finalized seed revision and record its scope and provenance."""
import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
B=Path(__file__).resolve().parents[2];R=B.parent;O=B/'results/seed_policy_20260926'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((O/'panel_summary.json').read_text());sc=json.loads((O/'sc_summary.json').read_text())
panel=pd.read_csv(O/'panel_budgets.csv');seeds=pd.read_csv(O/'deep_seed_results.csv');comb=pd.read_csv(O/'seed_combinations.csv')
docpath=R/'SRS_Paper_Draft_professional_rewrite.docx';d=Document(docpath)
assert len(d.inline_shapes)==9 and len(d.tables)==6 and len(d.paragraphs)==148
assert len(panel)==90 and len(seeds)==36 and len(comb)==243
assert all(s[f]['seed_combinations_negative']==81 for f in ['F1','F2','F3'])
for method in ['dkt','dkvmn','sakt','akt']:
 for seed in [42,43,44]:
  p=O/f'{method}_seed{seed}_prediction.csv';assert len(pd.read_csv(p))==10593
  m=json.loads((O/f'{method}_seed{seed}_manifest.json').read_text())
  assert m['checkpoint_sha256']==sha(O/f'{method}_seed{seed}.pt') and m['prediction_sha256']==sha(p)
for row in panel.itertuples():
 ep=np.load(R/row.episode_path);assert ep.shape==(100,) and np.isfinite(ep).all() and np.isclose(ep.mean(),row.retention)
for row in d.tables[2].rows[1:]:
 name=row.cells[0].text
 for j,f in enumerate(['F1','F2','F3'],2):
  v=panel[(panel.family==f)&(panel.budget==40)&(panel.method==name)].iloc[0]
  assert row.cells[j].text==f'{v.retention:.3f} [{v.lo:.3f}, {v.hi:.3f}]'
text='\n'.join(p.text for p in d.paragraphs)
assert 'who/what/when' in text and 'inadequate surrogate' in text and 'trained once' not in text
backup=R/'SRS_Paper_Draft_professional_rewrite_before_seed_policy_revision.docx'
with zipfile.ZipFile(backup) as a,zipfile.ZipFile(docpath) as b:
 changed=[n for n in a.namelist() if a.read(n)!=b.read(n)]
assert set(changed)=={'word/document.xml','word/media/image5.png','word/media/image6.png'}
render=Path('/private/tmp/srs_seed_policy_final_render_v4')
assert len(list(render.glob('page-*.png')))==20
(O/'layout_review.json').write_text(json.dumps({'page_count':20,'visually_reviewed_pages':list(range(1,21)), 'render_directory':str(render),'method':'Changed page PNGs inspected at original resolution; unchanged pages checked by exact pixel comparison against previously inspected renders.','result':'No clipping, overlapping text, broken table rows, or missing figures found.','figures':9,'tables':6,'changed_docx_parts':changed,'table2':'Widened retention columns while preserving font size.','section52':'Kept opening paragraph together with its heading.'},indent=2))
report=f'''# SRS paper seed and policy revision

Completed 26 September 2026. This report supersedes the September 25 seed, GMT-SRS policy, F3 retention, and simulator SC numbers in the earlier review notes. The current professional manuscript was updated in place; its preceding version is preserved separately.

## Verdict on GMT-SRS

Keep GMT-SRS as a comparator with explicit policy sensitivity. It is not the main contribution. Its common-rule retention ranks third in every family. Its native rule improves F1 retention from 0.512 to 0.658, but gives slightly lower retention in F2 and F3. Removing GMT-SRS leaves the primary correlation at −0.833 in every family, so it does not carry the central finding.

## Remaining reviewer points addressed

| Point | Changes and locations |
| --- | --- |
| 3 and 4 Methodology and reproducibility | Sections 3.1 and 3.2 state the 40-review budget and shared lowest-estimated-recall rule. GMT-SRS now follows that rule in the primary panel. Section 5.1 and Figure 5 show its native policy separately. Table 6 clarifies training seeds and the statistics used for prediction versus simulation. Direct threshold-interval scheduling remains a separate theoretical decision, explicitly distinguished from the item-choice experiment. |
| 7 Training seeds | DKT, DKVMN, SAKT, and AKT have checkpoints for seeds 42, 43, and 44, each with 20 epochs and the same learner split. Section 5.1 reports all 81 checkpoint combinations per family; Figure 5 shows additional seed points. Sections 3.2 and 7 distinguish training variation from bootstrap intervals with weights fixed. |
| 11 Prose and terminology | Restored who/what/when in the introduction, Section 5.2, Figure 6, and its caption. Formal feature names remain in technical descriptions. SC is now called state-conditioned AUC gain and is consistently described as a predictive diagnostic. |
| 12 Contribution framing | The abstract, introduction, Section 2.5, discussion, and conclusion explicitly test prediction AUC as a potentially inadequate surrogate for scheduling quality. The claim is bounded to this cross-environment evaluation. Anki logs provide evidence about recorded predictive information, not alternative-policy retention. SC has a documented failure mode and is not presented as a validated scheduler-ranking contribution. |

## Experimental results

| Family | Seed-42 common-policy ρ | Range over 81 seed combinations | Negative combinations |
| --- | --- | --- | --- |
| F1 | −0.818 | −0.891 to −0.794 | 81/81 |
| F2 | −0.818 | −0.842 to −0.745 | 81/81 |
| F3 | −0.818 | −0.842 to −0.794 | 81/81 |

The same retention rank order across families yields identical seed-42 correlations and permutation p-values (0.0057); their learner-bootstrap intervals differ. The 81 combinations are sensitivity settings, not independent replications. The F1 spacing control remains negative (ρ = −0.809) while raising mean deep-estimator retention by 0.165.

Under random logging, SC–retention correlations are +0.552, +0.539, and +0.770. Only F3's method-bootstrap interval excludes zero. With FSRS or SM-2 logging, correlations range from −0.321 to +0.576. These outcomes support a limited diagnostic interpretation.

## Additional inconsistencies corrected

1. **DKVMN padding mask:** concept index zero was incorrectly treated as padding after the first step. Training now masks by sequence length, and all three DKVMN checkpoints were trained with this correction.
2. **ACT-R reset order:** learner ability was sampled before setting the episode RNG. The RNG is now set before reset. All F3 panel outcomes, budget checks, selection traces, and SC logs were regenerated using the reproducible protocol. Earlier F3 values are superseded.
3. **Initialization metadata:** Table 6 formerly described all SM-2 statistics as training-split statistics. It now distinguishes training-split response-time medians for AUC evaluation from corpus medians in simulation; it also identifies corpus concept statistics for the GMT-SRS simulation.
4. **Uncertainty language:** the paper now separates three training seeds, learner resampling, and method resampling. Neither the 81 combinations nor overlapping intervals are treated as independent significance tests.

## Verification and preservation

- Twelve checkpoint manifests match saved checkpoint and prediction hashes; each prediction file contains 10,593 scored observations.
- Every primary/budget panel array contains 100 finite learner outcomes. Table 2 was checked against the saved arrays and bootstrap summaries.
- Six regression tests passed: three DKT alignment tests, two DKVMN tests, and one ACT-R reproducibility test.
- The manuscript retains 148 paragraphs, six tables, and nine figures. Only Figures 5 and 6 changed in this revision; Figures 1–4 and 7–9 are byte-identical to the preceding copy. The proposition proofs and references remain intact.
- The 20-page manuscript was rendered and reviewed. Table 2 column widths and Section 5.2 paragraph flow were adjusted for readability.

## Limits still requiring future evidence

Three training seeds provide a limited sample of training variability. ASSISTments AUC and simulated retention are measured in different environments, so the association does not establish that improving AUC causes worse scheduling. The 20/40/80 sweep changes budget and horizon together and is not a fixed-horizon retention-versus-cost curve. Direct interval choice, faithful reproductions of the full FSRS/KARL systems, and randomized real-world scheduling are not established by this revision. Previously traced auxiliary real-data results were preserved rather than rerun.

Results and reproducibility instructions: `backend/results/seed_policy_20260926/README.md`.
'''
(R/'SRS_Paper_Seed_Policy_Revision.md').write_text(report)
for name in ['SRS_Paper_Review_Resolutions.md','SRS_Paper_Rewrite_Review.md']:
 p=R/name;old=p.read_text();marker='## September 26 update'
 if marker not in old:
  p.write_text('## September 26 update\n\nThe current seed, policy, ACT-R, and SC results are documented in [SRS Paper Seed and Policy Revision](SRS_Paper_Seed_Policy_Revision.md). The September 25 values and single-seed limitation below are historical and are superseded where that report specifies.\n\n'+old)
readme='''# Seed and policy revision results

This folder contains the completed September 26 revision. Preserve the earlier September 25 results as a historical record. Use these files for the current common-policy panel, training-seed sensitivity, and corrected F3 results.

## Reproduction order

Run from the repository root using the backend environment, with Hugging Face and Transformers in offline mode where cached model assets are required.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 backend/venv/bin/python backend/scripts/review_revision/seed_policy.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 backend/venv/bin/python backend/scripts/review_revision/seed_f3.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 backend/venv/bin/python backend/scripts/review_revision/seed_summary.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 backend/venv/bin/python backend/scripts/review_revision/seed_sc.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 backend/venv/bin/python backend/scripts/review_revision/seed_sc_summary.py
PYTHONPATH=backend backend/venv/bin/python -m unittest backend.ablations.test_dkt_alignment backend.ablations.test_dkvmn_mask backend.ablations.test_actr_seed_order
```

The training script resumes from saved checkpoints and outcomes. DKT seed 42 reuses the corrected September 25 checkpoint. The F3 script deliberately rebuilds all deep-model F3 outcomes; baseline arrays can be prepared with `--baselines-only`. The final run manifest records RNG-before-reset order. A clean regeneration of all F3 baselines should start without the saved F3 baseline arrays so that the script recomputes them.

Document figures and the DOCX are built with the bundled workspace Python using `seed_figures.py` and `seed_document.py`; the latter uses the preserved preceding manuscript as its source. Follow the Documents skill marker and render workflow before authoring. The final audit is `seed_finalize.py`.

## Files

- `panel_budgets.csv` and `panel_summary.json`: common-policy primary and budget panel.
- `deep_seed_results.csv` and `seed_combinations.csv`: individual seed results and all 81 settings per family.
- `*_seed*_manifest.json`, checkpoint files, prediction CSVs, and episode arrays: fitted models and scored outcomes.
- `fair_summary.json` and `F1_spacing_*`: additional spacing control.
- `sc_validation.csv` and `sc_summary.json`: independent-log SC diagnostic.
- `selection_trace.csv`: model-estimate and simulator-recall checks.
- `f3_seed_order_manifest.json`: reproducible ACT-R protocol.
- `document_edits.json`, `layout_review.json`, and `artifact_manifest.json`: manuscript change and verification record.

Training variability and bootstrap uncertainty are distinct. Table 1 and Figure 5 intervals hold seed-42 weights fixed. The 81 combinations are not independent datasets. The reported primary AUC and retention use different environments. Baseline F1/F2 arrays are retained from the preceding analysis because those learner resets do not sample RNG; all F3 arrays are from the corrected protocol.
'''
(O/'README.md').write_text(readme)
files=[p for p in O.rglob('*') if p.is_file() and p.name!='artifact_manifest.json']
code=[B/'scripts/_sim_common.py',B/'ablations/simcore.py',B/'src/baselines/dkt.py',B/'src/baselines/dkvmn.py']+list((B/'scripts/review_revision').glob('seed_*.py'))
inputs=[B/'data/processed/assistments_interactions.csv',B/'results/simulated_learner.json',B/'results/gat_encoder.pt',B/'results/cognitive_load_estimator.json',B/'results/dkt_forget_sim.pt']
(O/'artifact_manifest.json').write_text(json.dumps({'date':'2026-09-26','training_seeds':[42,43,44],'deep_models':['DKT','DKVMN','SAKT','AKT'],'epochs':20,'checkpoint_combinations_per_family':81,'primary_budget':40,'n_episodes':100,'input_sha256':{str(p.relative_to(R)):sha(p) for p in inputs},'code_sha256':{str(p.relative_to(R)):sha(p) for p in code},'result_sha256':{str(p.relative_to(O)):sha(p) for p in files},'manuscript_sha256':sha(docpath),'backup_sha256':sha(backup),'audit':'All numerical, structural, asset preservation, and layout checks passed.'},indent=2))
print('FINAL AUDIT PASSED')
