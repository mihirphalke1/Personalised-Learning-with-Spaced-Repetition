# Review revision reproducibility

Run from the repository root. Existing results are preserved; new results stay in this directory.

```sh
PYTHONPATH=backend backend/venv/bin/python -m unittest discover -s backend/ablations -p test_dkt_alignment.py -v
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 backend/venv/bin/python backend/scripts/review_revision/panel.py
backend/venv/bin/python backend/scripts/review_revision/anki.py
backend/venv/bin/python backend/scripts/review_revision/mechanism.py
backend/venv/bin/python backend/scripts/review_revision/comparison.py
```

For the regression test, set `PYTHONPATH=backend`, or run `venv/bin/python -m unittest ablations.test_dkt_alignment -v` from `backend/`.

The Anki run uses all 70 TSV files; individual file hashes are in `anki_manifest.json`. It does not download or change the source data. Checkpoint and prediction caches make interrupted runs resumable. To change a protocol, use a new result directory rather than reusing caches.

`model_comparison.csv` combines the retained fitted ASSISTments AUC from `memory_fit_eval_v6.csv` with the same-split prior from `assist_prior.json`; the paired Duolingo rows from `duolingo_fit_eval_v6.csv`; and the new matched Anki rows from `anki_fit_eval.csv`. These auxiliary ASSISTments/Duolingo model fits were not rerun.

Document and figure generation use the Codex bundled Python. Missing matplotlib and scipy libraries were added to `/private/tmp/srs_review_plot_packages`; set `PYTHONPATH` to that directory for these commands:

```sh
PYTHONPATH=/private/tmp/srs_review_plot_packages /Users/aaryapatil/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 backend/scripts/review_revision/figures.py
PYTHONPATH=/private/tmp/srs_review_plot_packages /Users/aaryapatil/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 backend/scripts/review_revision/document.py
```

The document builder starts from the preserved pre-correction backup and updates the current professional rewrite. `document_edits.json` records paragraph replacements. `artifact_manifest.json` records hashes of source scripts, key inputs, and result files. `layout_review.json` records the final render check.
