"""Verify Anki source counts, replay the fitted model, and refit its diagnostic."""
import sys,json,logging
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B));O=B/'results/figure_table_audit_20260926';P=B/'results/review_revision_20260925'
from scripts.fit_anki import load_anki,build_traj,fsrs_replay
from scripts.run_anki_ope import STATE_FEATS,add_state_features
from src.baselines.fsrs import FSRS5_DEFAULT_W
if __name__=='__main__':
 torch.set_num_threads(2);logging.getLogger().setLevel(logging.ERROR)
 raw=load_anki(B/'data/raw/anki_full');counts={'n_reviews':len(raw),'n_collections':int(raw.user_id.nunique())};raw['original_card_id']=raw.card_id;raw.card_id=pd.factorize(pd.MultiIndex.from_frame(raw[['user_id','card_id']]))[0];raw=raw.sort_values(['user_id','review_time']).reset_index(drop=True);raw['is_test']=(raw.groupby('user_id').cumcount()>=.8*raw.groupby('user_id').y.transform('size')).astype(int)
 fit=raw[raw.is_test==0];prior=fit.groupby('card_id').y.mean();gp=float(fit.y.mean());G,DT,Y,TE,V,CARD=build_traj(raw);gt,dt,yt,tet,vt=map(torch.tensor,[G,DT,Y,TE,V]);weights=json.loads((P/'anki_fitted_weights.json').read_text())['w'];sel=vt.bool()&(tet>.5);sel[:,0]=False
 vals=[]
 for n,w in [('FSRS-fitted',weights),('FSRS-default',FSRS5_DEFAULT_W)]:
  with torch.no_grad():probs,mask=fsrs_replay(torch.tensor(w),gt,dt,vt)
  s=sel&mask.bool();vals.append({'model':n,'heldout_auc':float(roc_auc_score(yt[s].numpy(),probs[s].numpy())),'n_test':int(s.sum())})
 pp=np.broadcast_to(np.array([prior.get(c,gp) for c in CARD])[:,None],G.shape);vals.append({'model':'difficulty-prior','heldout_auc':roc_auc_score(Y[sel.numpy()],pp[sel.numpy()]),'n_test':int(sel.sum())});pd.DataFrame(vals).to_csv(O/'anki_fit_recomputed.csv',index=False);print('ANKI FIT',vals,flush=True)
 del G,DT,Y,TE,V,gt,dt,yt,tet,vt,pp,probs
 d=raw.rename(columns={'user_id':'student_id','y':'correct','i':'source_review_index'});d['concept_label']=d.card_id.astype(str);d['timestamp']=pd.to_datetime(d.review_time,unit='ms',utc=True);d=add_state_features(d);d['y']=d.correct;fresh=d[d.is_eval==1].reset_index(drop=True);cached=pd.read_parquet(P/'anki_repeat_predictions.parquet')
 for c in ['student_id','card_id','review_time','correct','is_test']+STATE_FEATS:assert np.array_equal(fresh[c].values,cached[c].values),c
 counts['n_repeat_reviews']=len(fresh);counts['n_test_repeat_reviews']=int(fresh.is_test.sum());print('ANKI SOURCE AND FEATURES MATCH',counts,flush=True)
 e=cached;del raw,d,fresh;cols=['FSRS','SM-2','Leitner','HLR','DifficultyPrior']
 def score(a,b):
  if len(a)<30 or len(b)<20 or a.y.nunique()<2 or b.y.nunique()<2:return None
  z=StandardScaler().fit(a[STATE_FEATS]);xa=z.transform(a[STATE_FEATS]);xb=z.transform(b[STATE_FEATS]);fit=LogisticRegression(max_iter=1000).fit(xa,a.y);p=fit.predict_proba(xb)[:,1];auc0=roc_auc_score(b.y,p);gap=b.log_delta_t-LinearRegression().fit(xa,a.log_delta_t).predict(xb);rows=[]
  for n in cols:
   if n=='DifficultyPrior':sc=0.
   else:
    zz=StandardScaler().fit(a[[n]]);m=LogisticRegression(max_iter=1000).fit(np.column_stack([xa,zz.transform(a[[n]])]),a.y);sc=roc_auc_score(b.y,m.predict_proba(np.column_stack([xb,zz.transform(b[[n]])]))[:,1])-auc0
   rows.append({'method':n,'auc':roc_auc_score(b.y,b[n]),'SC':sc})
  return rows,{'slope':float(np.corrcoef(gap,b.y-p)[0,1]),'rho':float(spearmanr([r['auc'] for r in rows],[r['SC'] for r in rows]).statistic),'n_fit':len(a),'n_test':len(b),'state_auc':auc0}
 rows,pooled=score(e[e.is_test==0],e[e.is_test==1]);pd.DataFrame(rows).to_csv(O/'anki_panel_recomputed.csv',index=False);per=[]
 for uid,g in e.groupby('student_id'):
  q=score(g[g.is_test==0],g[g.is_test==1])
  if q is not None:per.append({'collection':int(uid),**q[1]})
 pd.DataFrame(per).to_csv(O/'anki_collections_recomputed.csv',index=False);rng=np.random.default_rng(42);r=np.array([p['rho'] for p in per]);r=r[np.isfinite(r)];pooled.update(n_scorable=len(per),negative_slope_collections=sum(p['slope']<0 for p in per),mean_collection_rho=float(r.mean()),collection_rho_ci=np.quantile(r[rng.integers(len(r),size=(10000,len(r)))].mean(1),[.025,.975]).tolist());counts['pooled']=pooled
 e['interval_bucket']=pd.cut(e.delta_t,[-np.inf,1,3,7,14,30,90,np.inf],labels=['<1d','1–3d','3–7d','7–14d','14–30d','30–90d','90d+'],right=False);bk=e.groupby('interval_bucket',observed=False).agg(n=('y','size'),recall=('y','mean'),prior_recall=('past_recall_rate','mean')).reset_index();bk.to_csv(O/'anki_buckets_recomputed.csv',index=False)
 (O/'anki_recomputed.json').write_text(json.dumps(counts,indent=2));print('ANKI AUDIT COMPLETE',pooled,flush=True)
