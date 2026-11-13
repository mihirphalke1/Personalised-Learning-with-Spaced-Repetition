"""Repeat feature ablations with collection-local card identities and explicit splits."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B));O=B/'results/figure_table_audit_20260926'
from scripts.run_mechanism_crossdataset import load_assistments,load_duolingo,load_anki
from src.memory.memory_model import _build_concept_stats
from src.evaluation.harness import EvaluationHarness
rows=[];abl=[];meta=[]
for name,loader in [('ASSISTments',load_assistments),('Duolingo',load_duolingo),('Anki',load_anki)]:
 d=loader().sort_values(['user','time_ms']).reset_index(drop=True)
 if name=='Anki':d['item']=pd.factorize(pd.MultiIndex.from_frame(d[['user','item']]))[0]
 gu=d.groupby('user');rank=gu.cumcount();d['test']=rank>=.8*gu.y.transform('size');gp=d.loc[~d.test,'y'].mean()
 d['ability']=((gu.y.cumsum()-d.y)/rank.replace(0,np.nan)).fillna(gp)
 prior=d[~d.test].groupby('item').y.mean();d['difficulty']=d.item.map(prior).fillna(gp)
 prev=d.groupby(['user','item']).time_ms.shift(1);d['cold']=prev.isna().astype(float)
 gap=d.delta_t if name=='Anki' else (d.time_ms-prev)/86400000
 d['gap']=np.log1p(gap.fillna(0).clip(lower=0));tr=d[~d.test];te=d[d.test]
 def fit(fs):
  z=StandardScaler().fit(tr[fs]);m=LogisticRegression(max_iter=1000).fit(z.transform(tr[fs]),tr.y)
  return float(roc_auc_score(te.y,m.predict_proba(z.transform(te[fs]))[:,1])),dict(zip(fs,m.coef_[0]))
 ap,_=fit(['difficulty']);aa,_=fit(['difficulty','ability']);af,_=fit(['gap','cold']);ab,co=fit(['difficulty','ability','gap','cold'])
 rows.append({'dataset':name,'auc_difficulty_only':ap,'auc_whowhat':aa,'auc_forget':ab,'delta_auc':ab-aa,'coef_item_difficulty':co['difficulty'],'coef_user_ability':co['ability'],'coef_log_gap':co['gap'],'coef_is_cold':co['cold']})
 abl.append({'dataset':name,'auc_whowhat':aa,'auc_forget':af,'auc_both':ab,'pred_drop_remove_whowhat':ab-af,'pred_drop_remove_forget':ab-aa})
 meta.append({'dataset':name,'rows':len(d),'n_users':int(d.user.nunique()),'test_rows':len(te),'cold_definition':'no earlier observation of this user-item pair','training_item_prior':'fixed mean over training rows; never uses held-out outcomes'})
 print(name,rows[-1],flush=True)
pd.DataFrame(rows).to_csv(O/'mechanism.csv',index=False);pd.DataFrame(abl).to_csv(O/'shortcut_ablation.csv',index=False)
(O/'mechanism_manifest.json').write_text(json.dumps(meta,indent=2))
d=pd.read_csv(B/'data/processed/assistments_interactions.csv');ids=np.sort(d.student_id.unique());tr=d[d.student_id.isin(ids[:int(.8*len(ids))])];te=d[~d.student_id.isin(ids[:int(.8*len(ids))])];cs=_build_concept_stats(tr);gp=float(tr.correct.mean())
class Prior:
 def update(self,*args,**kwargs):pass
 def retrievability(self,student_id,concept_label,at_time):return cs[concept_label].mean_accuracy if concept_label in cs else gp
r=EvaluationHarness(Prior(),'fixed difficulty prior').evaluate(te)
(O/'assist_prior.json').write_text(json.dumps({'auc':r.auc_roc,'n_test':r.n_test_interactions},indent=2));print('ASSIST_PRIOR',r.auc_roc,flush=True)
