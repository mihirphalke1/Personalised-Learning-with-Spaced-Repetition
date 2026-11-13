"""Assemble within-dataset matched model/prior comparisons with explicit provenance."""
from pathlib import Path
import json,pandas as pd
B=Path(__file__).resolve().parents[2];O=B/'results/review_revision_20260925';R=B/'results'
mem=pd.read_csv(R/'memory_fit_eval_v6.csv');duo=pd.read_csv(R/'duolingo_fit_eval_v6.csv').set_index('model');anki=pd.read_csv(O/'anki_fit_eval.csv').set_index('model');prior=json.loads((O/'assist_prior.json').read_text())
rows=[{'dataset':'ASSISTments','model':'Fitted memory + transfer','memory_auc':float(mem[(mem.model=='fitted')&(mem['lambda']==.05)].heldout_auc.iloc[0]),'prior_auc':prior['auc'],'n_test':prior['n_test'],'source_model':'memory_fit_eval_v6.csv','source_prior':'assist_prior.json'}, {'dataset':'Duolingo','model':'Fitted rescaled memory','memory_auc':duo.loc['fitted(rescaled)','AUC_all'],'prior_auc':duo.loc['difficulty-prior','AUC_all'],'n_test':None,'source_model':'duolingo_fit_eval_v6.csv','source_prior':'duolingo_fit_eval_v6.csv'}, {'dataset':'Anki','model':'Fitted FSRS-style','memory_auc':anki.loc['FSRS-fitted','heldout_auc'],'prior_auc':anki.loc['difficulty-prior','heldout_auc'],'n_test':anki.loc['FSRS-fitted','n_test'],'source_model':'anki_fit_eval.csv','source_prior':'anki_fit_eval.csv'}]
pd.DataFrame(rows).to_csv(O/'model_comparison.csv',index=False)
