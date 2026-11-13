"""Re-evaluate every SC method on shared corrected logs; no legacy scores reused."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B));O=B/'results/seed_policy_20260926'
from scripts import _sim_common as sim
from scripts.review_revision.seed_policy import OUT,model_instance,wrapper
from scripts.review_revision.seed_sc import RandomLogger
from scripts.review_revision.panel import stats
from ablations.simcore import make_family_learner,generate_logs,add_state_features,STATE_FEATS
from src.baselines.sm2 import SM2Scheduler
from src.baselines.fsrs import FSRSScheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.leitner import LeitnerScheduler
from src.baselines.karl import KARLScheduler
from src.baselines.gmt_srs import GMTScheduler
from src.memory.memory_model import MemoryModel,MemoryParams
if __name__=='__main__':
 torch.set_num_threads(2);art=sim.load_artifacts();df,cs,labels,emb,mapping,load=art
 ids=np.sort(df.student_id.unique());train=df[df.student_id.isin(ids[:int(.8*len(ids))])]
 theta=HLRScheduler.fit(train).theta
 models={}
 for n in ['DKT','DKVMN','SAKT','AKT']:
  m=model_instance(n,len(mapping));m.load_state_dict(torch.load(OUT/f'{n.lower()}_seed42.pt',weights_only=True,map_location='cpu'));models[n]=m.eval()
 # Build the expensive semantic encoder once, then reset all state per log.
 karl=KARLScheduler.build(train)
 import copy
 def method(n):
  if n in models:return wrapper(n,models[n],mapping)
  if n=='SM-2':return SM2Scheduler.from_concept_stats(cs)
  if n=='FSRS':return FSRSScheduler.from_concept_stats(cs)
  if n=='Leitner':return LeitnerScheduler()
  if n=='HLR':return HLRScheduler(theta.copy())
  if n=='KARL':return copy.deepcopy(karl)
  if n=='GMT-SRS':return GMTScheduler(MemoryModel(cs,MemoryParams(transfer_lambda=.05)),emb,mapping,transfer_lambda=.05,spacing_k=3,spacing_penalty=.3)
 names=['SM-2','HLR','KARL','DKT','DKVMN','GMT-SRS','FSRS','SAKT','AKT','Leitner'];rows=[];summ={};panel=pd.read_csv(OUT/'panel_budgets.csv');panel=panel[panel.budget==40]
 for family in ['F1','F2','F3']:
  for logger in ['random','FSRS','SM-2']:
   path=O/f'sc_{family}_{logger}_log.parquet'
   if path.exists():lg=pd.read_parquet(path)
   else:
    lg=add_state_features(generate_logs(RandomLogger() if logger=='random' else method(logger),make_family_learner(family,art),labels,n_episodes=60,seed_base=50000,sched_seed=11)).sort_values(['student_id','timestamp']).reset_index(drop=True)
    for n in names:
     s=method(n);vs=[]
     for r in lg.itertuples():
      vs.append(s.retrievability(r.student_id,r.concept_label,r.timestamp));s.update(r.student_id,r.concept_label,r.correct,r.response_time_ms,r.timestamp)
     lg[n]=vs
    lg.to_parquet(path,index=False)
   e=lg[lg.is_eval==1];ids=sorted(e.student_id.unique());a=e[e.student_id.isin(ids[:30])];b=e[e.student_id.isin(ids[30:])]
   z=StandardScaler().fit(a[STATE_FEATS]);xa=z.transform(a[STATE_FEATS]);xb=z.transform(b[STATE_FEATS]);base=LogisticRegression(max_iter=1000).fit(xa,a.correct);auc0=roc_auc_score(b.correct,base.predict_proba(xb)[:,1]);gap=b.log_delta_t-LinearRegression().fit(xa,a.log_delta_t).predict(xb)
   vals=[]
   for n in names:
    q=StandardScaler().fit(a[[n]]);fit=LogisticRegression(max_iter=1000).fit(np.column_stack([xa,q.transform(a[[n]])]),a.correct);sc=roc_auc_score(b.correct,fit.predict_proba(np.column_stack([xb,q.transform(b[[n]])]))[:,1])-auc0
    rows.append({'family':family,'logger':logger,'method':n,'SC':float(sc),'residual_gap_variance':float(np.var(gap)),'baseline_auc':auc0,'n_fit':len(a),'n_test':len(b)})
    vals.append(sc)
   r=panel[panel.family==family].set_index('method').loc[names].retention
   summ[family+'_'+logger]=stats(vals,r)
   print(family,logger,summ[family+'_'+logger]['rho'],flush=True)
 pd.DataFrame(rows).to_csv(O/'sc_validation.csv',index=False);(O/'sc_summary.json').write_text(json.dumps(summ,indent=2))
 print('FULL SC AUDIT COMPLETE',flush=True)
