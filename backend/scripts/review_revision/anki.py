"""Versioned Anki analysis with chronological fitting and held-out scoring."""
import sys,json,hashlib,time,logging
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,LinearRegression
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B));O=B/'results/review_revision_20260925';O.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');torch.set_num_threads(2)
from scripts.fit_anki import load_anki,build_traj,fsrs_replay
from scripts.run_anki_ope import add_state_features,STATE_FEATS
from src.baselines.fsrs import FSRS5_DEFAULT_W,FSRSScheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.sm2 import SM2Scheduler
from src.baselines.leitner import LeitnerScheduler

if __name__=='__main__':
 t=time.time();raw=load_anki(B/'data/raw/anki_full');print('DATA',len(raw),raw.user_id.nunique(),flush=True)
 files=sorted((B/'data/raw/anki_full').rglob('*.tsv'))
 manifest={'files':[{'path':str(p.relative_to(B)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],
 'n_reviews':len(raw),'n_collections':int(raw.user_id.nunique()),'split':'first 80% of each collection chronologically for parameter and diagnostic fitting; final 20% for scoring',
 'fsrs_epochs':300,'fsrs_learning_rate':.02,'trajectory_limit':30,'fsrs_ope_updates':'observed Anki grade, after predicting the response','difficulty_prior_sc':'zero by construction; already included in state features'}
 # A card identifier is local to its collection.
 raw['original_card_id']=raw.card_id
 raw['card_id']=pd.factorize(pd.MultiIndex.from_frame(raw[['user_id','card_id']]))[0]
 raw=raw.sort_values(['user_id','review_time']).reset_index(drop=True)
 rank=raw.groupby('user_id').cumcount();count=raw.groupby('user_id').y.transform('size')
 raw['is_test']=(rank>=.8*count).astype(int)
 fit=raw[raw.is_test==0];prior=fit.groupby('card_id').y.mean();gp=float(fit.y.mean())
 G,DT,Y,TE,V,CARD=build_traj(raw);Gt,DTt,Yt,TEt,Vt=[torch.tensor(a) for a in (G,DT,Y,TE,V)]
 print('TRAJECTORIES',len(G),flush=True)
 path=O/'anki_fitted_weights.json'
 if path.exists():weights=json.loads(path.read_text())['w']
 else:
  w=torch.tensor(FSRS5_DEFAULT_W,dtype=torch.float32,requires_grad=True);opt=torch.optim.Adam([w],lr=.02)
  trainmask=Vt.bool()&(TEt<.5)
  for ep in range(1,301):
   opt.zero_grad();probs,mask=fsrs_replay(w,Gt,DTt,Vt);m=(mask.bool()&trainmask).float()
   loss=(torch.nn.functional.binary_cross_entropy(probs.clamp(1e-6,1-1e-6),Yt,reduction='none')*m).sum()/m.sum()
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite FSRS loss')
   loss.backward();opt.step()
   if ep==1 or ep%50==0:print('FSRS',ep,float(loss.detach()),round(time.time()-t),flush=True)
  weights=w.detach().tolist();path.write_text(json.dumps({'w':weights,'epochs':300},indent=2))
 _,pm=fsrs_replay(torch.tensor(FSRS5_DEFAULT_W),Gt,DTt,Vt);sel=pm.bool()&Vt.bool()&(TEt>.5);yt=Yt[sel].numpy()
 fitrows=[]
 for name,ww in [('FSRS-fitted',weights),('FSRS-default',FSRS5_DEFAULT_W)]:
  with torch.no_grad():p,_=fsrs_replay(torch.tensor(ww),Gt,DTt,Vt)
  fitrows.append({'model':name,'heldout_auc':roc_auc_score(yt,p[sel].numpy()),'n_test':len(yt)})
 pp=np.array([prior.get(c,gp) for c in CARD]);pred=np.broadcast_to(pp[:,None],G.shape)[sel.numpy()]
 fitrows.append({'model':'difficulty-prior','heldout_auc':roc_auc_score(yt,pred),'n_test':len(yt)})
 pd.DataFrame(fitrows).to_csv(O/'anki_fit_eval.csv',index=False);print('FIT',fitrows,flush=True)
 del Gt,DTt,Yt,TEt,Vt,G,DT,Y,TE,V
 d=raw.rename(columns={'user_id':'student_id','y':'correct','i':'source_review_index'}).copy()
 d['concept_label']=d.card_id.astype(str);d['timestamp']=pd.to_datetime(d.review_time,unit='ms',utc=True)
 d=add_state_features(d);d['y']=d.correct
 # All repeat-card features are past-only. Global fill values affect only excluded first exposures.
 hlr=HLRScheduler.fit(d[d.is_test==0][['student_id','concept_label','timestamp','correct']]);manifest['hlr_theta']=hlr.theta.tolist()
 class RatedFSRS(FSRSScheduler):
  def _grade(self,*args):return self.observed_grade
 methods={'FSRS':RatedFSRS(w=tuple(weights)),'SM-2':SM2Scheduler(),'Leitner':LeitnerScheduler(),'HLR':hlr}
 for name,s in methods.items():
  cache=O/f'anki_{name}_predictions.npy'
  if cache.exists():pred=np.load(cache)
  else:
   pred=np.full(len(d),np.nan)
   for j,r in enumerate(d.itertuples()):
    if r.is_eval:pred[r.Index]=s.retrievability(r.student_id,r.concept_label,r.timestamp)
    if name=='FSRS':s.observed_grade=int(r.review_rating)
    s.update(r.student_id,r.concept_label,int(r.correct),0,r.timestamp)
   np.save(cache,pred)
  d[name]=pred;print('REPLAY',name,round(time.time()-t),flush=True)
 d['DifficultyPrior']=d.past_recall_rate
 cols=list(methods)+['DifficultyPrior'];e=d[d.is_eval==1].copy();e.to_parquet(O/'anki_repeat_predictions.parquet',index=False)
 def score(a,b):
  if len(a)<30 or len(b)<20 or a.y.nunique()<2 or b.y.nunique()<2:return None
  scaler=StandardScaler().fit(a[STATE_FEATS]);xa=scaler.transform(a[STATE_FEATS]);xb=scaler.transform(b[STATE_FEATS])
  base=LogisticRegression(max_iter=1000).fit(xa,a.y);p0=base.predict_proba(xb)[:,1];a0=roc_auc_score(b.y,p0)
  gap=b.log_delta_t.values-LinearRegression().fit(xa,a.log_delta_t).predict(xb)
  slope=float(np.corrcoef(gap,b.y-p0)[0,1]);rows=[]
  for name in cols:
   if name=='DifficultyPrior':lift=0.0
   else:
    z=StandardScaler().fit(a[[name]]);aa=np.column_stack([xa,z.transform(a[[name]])]);bb=np.column_stack([xb,z.transform(b[[name]])])
    model=LogisticRegression(max_iter=1000).fit(aa,a.y);lift=roc_auc_score(b.y,model.predict_proba(bb)[:,1])-a0
   rows.append({'method':name,'auc':float(roc_auc_score(b.y,b[name])),'SC':float(lift)})
  return rows,{'slope':slope,'state_auc':a0,'n_fit':len(a),'n_test':len(b),'rho':float(spearmanr([r['auc'] for r in rows],[r['SC'] for r in rows]).statistic)}
 a=e[e.is_test==0];b=e[e.is_test==1];rows,pooled=score(a,b);pd.DataFrame(rows).to_csv(O/'anki_heldout_panel.csv',index=False)
 per=[];permethod=[]
 for uid,g in e.groupby('student_id'):
  v=score(g[g.is_test==0],g[g.is_test==1])
  if v is None:continue
  rr,ss=v;per.append({'collection':int(uid),**ss});permethod.extend([{'collection':int(uid),**r} for r in rr])
 pd.DataFrame(per).to_csv(O/'anki_collection_scores.csv',index=False);pd.DataFrame(permethod).to_csv(O/'anki_collection_methods.csv',index=False)
 rng=np.random.default_rng(42);rs=np.array([r['rho'] for r in per]);rs=rs[np.isfinite(rs)]
 pooled.update({'n_scorable':len(per),'negative_slope_collections':sum(r['slope']<0 for r in per),'mean_collection_rho':float(rs.mean()),'collection_rho_ci':np.quantile(rs[rng.integers(len(rs),size=(10000,len(rs)))].mean(axis=1),[.025,.975]).tolist()})
 e['interval_bucket']=pd.cut(e.delta_t,[-np.inf,1,3,7,14,30,90,np.inf],labels=['<1d','1–3d','3–7d','7–14d','14–30d','30–90d','90d+'],right=False)
 buckets=e.groupby('interval_bucket',observed=False).agg(n=('y','size'),recall=('y','mean'),prior_recall=('past_recall_rate','mean')).reset_index();buckets.to_csv(O/'anki_buckets.csv',index=False)
 manifest.update({'pooled':pooled,'n_repeat_reviews':len(e),'elapsed_seconds':time.time()-t,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 (O/'anki_manifest.json').write_text(json.dumps(manifest,indent=2));print('DONE',pooled,round(time.time()-t),flush=True)
