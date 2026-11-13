"""Calculate SC panel correlations from saved corrected scores and retention."""
import json
import sys
from pathlib import Path

import pandas as pd

B=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B))
from scripts.review_revision.panel import stats
from scripts.review_revision.seed_policy import OUT,FAMILIES

results=pd.read_csv(OUT/'sc_validation.csv')
panel=pd.read_csv(OUT/'panel_budgets.csv')
panel=panel[panel.budget==40]
scores={}
for family in FAMILIES:
    p=panel[panel.family==family].set_index('method')
    for logger in ['random','FSRS','SM-2']:
        v=results[(results.family==family)&(results.logger==logger)].set_index('method')
        v=v.loc[p.index]
        scores[family+'_'+logger]=stats(v.SC.values,p.retention.values)
(OUT/'sc_summary.json').write_text(json.dumps(scores,indent=2))
print(OUT/'sc_summary.json')
