"""Recompute saved prediction and episode summaries and the synthetic experiment."""
import sys,json,itertools,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B));R=B.parent;O=B/'results/figure_table_audit_20260926';N=B/'results/seed_policy_20260926';P=B/'results/review_revision_20260925'
from scripts.review_revision.panel import stats
from scripts.run_theory_frontier import simulate,fit_level,sweep,summarize,sensitivity
results={};auc={}
for p in list(N.glob('*_prediction.csv'))+list(P.glob('*_prediction.csv')):
 d=pd.read_csv(p);v=float(roc_auc_score(d.correct,d.R_pred));auc[str(p.relative_to(B))]={'auc':v,'n':len(d)}
results['prediction_auc']=auc
panel=pd.read_csv(N/'panel_budgets.csv');rng=np.random.default_rng(42);errors=[]
for row in panel.itertuples():
 ep=np.load(R/row.episode_path);ci=np.quantile(ep[rng.integers(100,size=(10000,100))].mean(1),[.025,.975])
 if not (np.isclose(ep.mean(),row.retention,atol=1e-14) and np.allclose(ci,[row.lo,row.hi],atol=1e-14)):errors.append([row.family,row.budget,row.method])
results['episode_summary_mismatches']=errors;ss={}
for f in ['F1','F2','F3']:
 q=panel[(panel.family==f)&(panel.budget==40)]
 ss[f]=stats(q.auc,q.retention,[np.load(R/p) for p in q.episode_path])
 for group,members in [('deep',['DKT','DKVMN','SAKT','AKT']),('nondeep',['SM-2','HLR','KARL','GMT-SRS','FSRS','Leitner'])]:
  sub=q[q.method.isin(members)];ss[f][group]=stats(sub.auc,sub.retention)
results['primary_recomputed']=ss
comb=pd.read_csv(N/'seed_combinations.csv');errors=[]
for row in comb.itertuples():
 q=panel[(panel.family==row.family)&(panel.budget==40)].copy().set_index('method')
 for n,s in zip(['DKT','DKVMN','SAKT','AKT'],map(int,row.seeds.split('-'))):
  q.loc[n,'auc']=auc[f'results/seed_policy_20260926/{n.lower()}_seed{s}_prediction.csv']['auc'];q.loc[n,'retention']=np.load(N/f'{row.family}_{n.lower()}_seed{s}_episodes.npy').mean()
 if not np.isclose(spearmanr(q.auc,q.retention).statistic,row.rho_common_ten):errors.append(row.seeds)
results['seed_combination_mismatches']=errors
tr=pd.read_csv(N/'selection_trace.csv');diff=tr.selected_true_recall-tr.minimum_true_recall
results['selection_trace']={'n':len(tr),'mean_gap':float(diff.mean()),'fraction_gt_point1':float((diff>.1).mean()),'argmin_matches':bool(np.allclose(tr.selected_estimate,tr.minimum_estimate))}
# Original seed reproduced from its generative model, without touching archived files.
d,c,t=simulate(7);fr,t=sweep(fit_level(d),t);su=summarize(fr,t);sens=sensitivity(7)
fr.to_csv(O/'theory_frontier_recomputed.csv',index=False);sens.to_csv(O/'theory_sensitivity_recomputed.csv',index=False)
results['theory_recomputed']=su
old=pd.read_csv(B/'results/theory_frontier_v6.csv');results['theory_grid_matches']=bool(np.allclose(fr,old));old=pd.read_csv(B/'results/theory_frontier_sensitivity_v6.csv');results['theory_sensitivity_matches']=bool(np.allclose(sens,old))
results['theory_peak_sensitivity_gap']=float(sens.scheduling_gap.max())
# Hash every original Anki source against the recorded snapshot.
m=json.loads((P/'anki_manifest.json').read_text());results['anki_source_hash_mismatches']=[r['path'] for r in m['files'] if hashlib.sha256((B/r['path']).read_bytes()).hexdigest()!=r['sha256']]
(O/'recomputed.json').write_text(json.dumps(results,indent=2));print('NUMERICAL RECOMPUTATION COMPLETE',su,flush=True)
