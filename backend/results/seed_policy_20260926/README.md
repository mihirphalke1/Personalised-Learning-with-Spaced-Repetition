> Audit update (26 September 2026): the ACT-R SC rows below are superseded by the full shared-log replay in SRS_Paper_Figure_Table_Audit.md. Random-logging rho is +0.758, CI [+0.280, +0.988], and non-deep mean SC is +0.0164. Every method is now replayed on each shared log; the earlier mixed-log scores should not be reused.

# Seed and policy revision results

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
