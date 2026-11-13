"""Reproduce the manuscript panel after correcting DKT training alignment."""
import sys, json, logging, hashlib, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
B=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(B))
O=B/'results/review_revision_20260925'; O.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s'); torch.set_num_threads(2)
from scripts import _sim_common as sim
from ablations.simcore import make_family_learner, generate_logs, add_state_features, STATE_FEATS
from src.memory.memory_model import MemoryModel, MemoryParams, _build_concept_stats
from src.baselines.dkt import DKTModel, DKTScheduler, train_dkt
from src.baselines.dkvmn import DKVMN, DKVMNScheduler
from src.baselines.sakt import SAKTScheduler
from src.baselines.akt import AKTScheduler
from src.baselines.sm2 import SM2Scheduler
from src.baselines.fsrs import FSRSScheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.leitner import LeitnerScheduler
from src.baselines.karl import KARLScheduler
from src.baselines.gmt_srs import GMTScheduler
from src.baselines.spacing_policy import SpacingPolicyScheduler
from src.baselines.dkt_forget import DKTForgetScheduler
from src.evaluation.harness import EvaluationHarness
from pykt.models.sakt import SAKT
from pykt.models.akt import AKT
from pykt.models.dkt_forget import DKTForget
P=['SM-2','HLR','KARL','DKT/DRL-SRS','DKVMN','GMT-SRS','FSRS','SAKT','AKT','Leitner']
DEEP=['DKT/DRL-SRS','DKVMN','SAKT','AKT']

def rowcorr(a,b):
 a=rankdata(a,axis=-1); b=rankdata(b,axis=-1); a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True)
 with np.errstate(invalid='ignore',divide='ignore'): return (a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))

def stats(x,y,episodes=None):
 x=np.asarray(x);y=np.asarray(y);rng=np.random.default_rng(42);n=len(x)
 rho=float(spearmanr(x,y).statistic)
 null=rowcorr(np.broadcast_to(x,(200000,n)),y[np.argsort(rng.random((200000,n)),axis=1)])
 p=(np.count_nonzero(np.abs(null)>=abs(rho)-1e-12)+1)/200001
 ix=rng.integers(n,size=(10000,n)); boot=rowcorr(x[ix],y[ix]); ci=np.nanquantile(boot,[.025,.975]).tolist()
 d={'rho':rho,'p_mc':float(p),'panel_ci':ci,'loo':[float(spearmanr(np.delete(x,i),np.delete(y,i)).statistic) for i in range(n)]}
 if episodes is not None:
  ep=np.asarray(episodes); idx=rng.integers(ep.shape[1],size=(10000,ep.shape[1])); br=ep[:,idx].mean(axis=2).T
  d['learner_ci']=np.nanquantile(rowcorr(np.broadcast_to(x,br.shape),br),[.025,.975]).tolist()
 return d

if __name__=='__main__':
 t=time.time();art=sim.load_artifacts();df,cs,labels,emb,graphmap,load=art
 mapping={v:i for i,v in enumerate(sorted(df.concept_label.unique()))};N=len(mapping)
 assert mapping==graphmap, 'Checkpoint concept mapping needs reconciliation'
 students=np.sort(df.student_id.unique());trids=students[:int(.8*len(students))]
 train=df[df.student_id.isin(trids)].copy();test=df[~df.student_id.isin(trids)].copy();cstrain=_build_concept_stats(train)
 torch.manual_seed(42);np.random.seed(42)
 ck=O/'dkt_next_response_seed42.pt'
 if ck.exists():
  dkt=DKTModel(N,128,.2);dkt.load_state_dict(torch.load(ck,weights_only=True))
 else:
  dkt=train_dkt(train,mapping,n_concepts=N,n_epochs=20,device=torch.device('cpu'));torch.save(dkt.state_dict(),ck)
 def ld(m,f):m.load_state_dict(torch.load(B/'results'/f,weights_only=True,map_location='cpu'));return m.eval()
 models={'DKT/DRL-SRS':dkt.eval(), 'DKVMN':ld(DKVMN(num_c=N,dim_s=50,size_m=20,dropout=.2,emb_type='qid'),'dkvmn_sim.pt'),
 'SAKT':ld(SAKT(num_c=N,seq_len=200,emb_size=64,num_attn_heads=8,dropout=.2,emb_type='qid'),'sakt_sim.pt'),
 'AKT':ld(AKT(n_question=N,n_pid=0,d_model=64,n_blocks=2,dropout=.2,num_attn_heads=8,kq_same=1,emb_type='qid'),'akt_sim.pt')}
 fc=torch.load(B/'results/dkt_forget_sim.pt',weights_only=False,map_location='cpu');g=fc['gap_cfg']
 fm=DKTForget(num_c=N,**g,emb_size=64,dropout=.2,emb_type='qid');fm.load_state_dict(fc['state']);fm.eval()
 theta=HLRScheduler.fit(train).theta
 def make(n,stats=cs):
  if n=='SM-2':return SM2Scheduler.from_concept_stats(stats)
  if n=='FSRS':return FSRSScheduler.from_concept_stats(stats)
  if n=='Leitner':return LeitnerScheduler()
  if n=='HLR':return HLRScheduler(theta.copy())
  if n=='KARL':return KARLScheduler.build(train)
  if n=='GMT-SRS':return GMTScheduler(MemoryModel(stats,MemoryParams(transfer_lambda=.05)),emb,mapping,transfer_lambda=.05,spacing_k=3,spacing_penalty=.3)
  if n=='DKT-Forget':return DKTForgetScheduler(fm,mapping,g,device=torch.device('cpu'))
  cls={'DKT/DRL-SRS':DKTScheduler,'DKVMN':DKVMNScheduler,'SAKT':SAKTScheduler,'AKT':AKTScheduler}[n]
  return cls(models[n],mapping,device=torch.device('cpu'))
 auc={}
 for n in P+['DKT-Forget']:
  f=O/(n.replace('/','_')+'_prediction.csv')
  if f.exists():
   z=pd.read_csv(f);a=roc_auc_score(z.correct,z.R_pred)
  else:a=EvaluationHarness(make(n,cstrain),n).evaluate(test,output_path=f).auc_roc
  auc[n]=float(a);print('AUC',n,a,flush=True)
 (O/'prediction_auc.json').write_text(json.dumps(auc,indent=2))
 rows=[];eps={};summary={};rng=np.random.default_rng(42)
 for fam in ['F1','F2','F3']:
  for budget in [40,20,80]:
   sim.MAX_STEPS=budget
   for j,n in enumerate(P,start=1):
    f=O/(f'{fam}_{budget}_'+n.replace('/','_')+'_episodes.npy')
    if f.exists():e=np.load(f)
    else:
     _,e=sim.run_sim(make(n),make_family_learner(fam,art),load,labels,sched_seed=j);e=np.array(e);np.save(f,e)
    ci=np.quantile(e[rng.integers(len(e),size=(10000,len(e)))].mean(axis=1),[.025,.975])
    rows.append({'family':fam,'budget':budget,'method':n,'auc':auc[n],'retention':float(e.mean()),'lo':ci[0],'hi':ci[1]})
    if budget==40:eps[(fam,n)]=e
   print('SIM',fam,budget,round(time.time()-t),flush=True)
  q=pd.DataFrame(rows);q=q[(q.family==fam)&(q.budget==40)].set_index('method').loc[P]
  summary[fam]=stats(q.auc.values,q.retention.values,[eps[(fam,n)] for n in P])
  summary[fam]['without_gmt']=float(spearmanr(q.drop('GMT-SRS').auc,q.drop('GMT-SRS').retention).statistic)
  for name,group in [('deep',DEEP),('nondeep',[n for n in P if n not in DEEP])]:summary[fam][name]=stats(q.loc[group].auc.values,q.loc[group].retention.values)
 pd.DataFrame(rows).to_csv(O/'panel_budgets.csv',index=False)
 sim.MAX_STEPS=40
 fair={};native_forget=sim.run_sim(make('DKT-Forget'),make_family_learner('F1',art),load,labels,sched_seed=11)[0]['avg_final_retention']
 for j,n in enumerate(DEEP+['DKT-Forget'],start=1):
  _,e=sim.run_sim(SpacingPolicyScheduler(make(n),3,.3),make_family_learner('F1',art),load,labels,sched_seed=j)
  fair[n]=float(np.mean(e))
 fairpanel=[fair.get(n,float(eps[('F1',n)].mean())) for n in P]+[fair['DKT-Forget']]
 summary['fair']=stats([auc[n] for n in P+['DKT-Forget']],fairpanel)
 keep=[n for n in P if n!='GMT-SRS']+['DKT-Forget']
 summary['fair']['without_gmt']=float(spearmanr([auc[n] for n in keep],[fair.get(n,float(eps[('F1',n)].mean()) if n!='DKT-Forget' else 0) for n in keep]).statistic)
 summary['fair']['native_forget']=native_forget;summary['fair']['retentions']=fair
 summary['fair']['mean_deep_lift']=float(np.mean([fair[n]-(native_forget if n=='DKT-Forget' else eps[('F1',n)].mean()) for n in DEEP+['DKT-Forget']]))
 (O/'panel_summary.json').write_text(json.dumps(summary,indent=2))
 # Record selection predictions and simulator recall separately for the corrected DKT.
 traces=[]
 from datetime import timedelta
 for n in DEEP:
  s=make(n);lr=make_family_learner('F3',art)
  for ep in range(10):
   sid=50000+ep;rr=np.random.default_rng(20000+ep);lr.reset(student_id=sid);lr.rng=np.random.default_rng(120000+ep)
   seen=rr.choice(labels,size=8,replace=False).tolist()
   for i,l in enumerate(seen):
    ts=sim.T0-timedelta(days=8-i);resp=lr.respond(l,ts);s.update(sid,l,resp.correct,resp.rt_ms,ts)
   for step in range(40):
    ts=sim.T0+timedelta(days=step);pr={l:s.retrievability(sid,l,ts) for l in seen};chosen=min(pr,key=pr.get)
    truths={l:lr.retrievability(l,ts) for l in seen}
    traces.append({'method':n,'episode':ep,'step':step,'selected_estimate':pr[chosen],'minimum_estimate':min(pr.values()),'selected_true_recall':truths[chosen],'minimum_true_recall':min(truths.values())})
    resp=lr.respond(chosen,ts);s.update(sid,chosen,resp.correct,resp.rt_ms,ts)
 pd.DataFrame(traces).to_csv(O/'selection_trace.csv',index=False)
 # Independent random and competent-policy logs; fit SC on disjoint learner halves.
 class Random:
  def __init__(self):self.r=np.random.default_rng(2026)
  def select(self,sid,seen,t):return self.r.choice(seen),{}
  def update(self,*args):pass
 scrows=[];scsum={}
 for fam in ['F1','F2','F3']:
  for logger in ['random','FSRS','SM-2']:
   lg=generate_logs(Random() if logger=='random' else make(logger),make_family_learner(fam,art),labels,n_episodes=60,seed_base=50000,sched_seed=11)
   lg=add_state_features(lg).sort_values(['student_id','timestamp']).reset_index(drop=True)
   for n in P:
    s=make(n);pred=[]
    for r in lg.itertuples():
     pred.append(s.retrievability(r.student_id,r.concept_label,r.timestamp));s.update(r.student_id,r.concept_label,r.correct,r.response_time_ms,r.timestamp)
    lg[n]=pred
   e=lg[lg.is_eval==1];ids=sorted(e.student_id.unique());a=e[e.student_id.isin(ids[:30])];b=e[e.student_id.isin(ids[30:])]
   scaler=StandardScaler().fit(a[STATE_FEATS]);xa=scaler.transform(a[STATE_FEATS]);xb=scaler.transform(b[STATE_FEATS]);ya=a.correct.values;yb=b.correct.values
   base=LogisticRegression(max_iter=1000).fit(xa,ya);ab=roc_auc_score(yb,base.predict_proba(xb)[:,1])
   gap=b.log_delta_t.values-LinearRegression().fit(xa,a.log_delta_t).predict(xb)
   scores=[]
   for n in P:
    z=StandardScaler().fit(a[[n]]);aa=np.column_stack([xa,z.transform(a[[n]])]);bb=np.column_stack([xb,z.transform(b[[n]])])
    sc=roc_auc_score(yb,LogisticRegression(max_iter=1000).fit(aa,ya).predict_proba(bb)[:,1])-ab;scores.append(float(sc))
    scrows.append({'family':fam,'logger':logger,'method':n,'SC':sc,'residual_gap_variance':float(np.var(gap))})
   scsum[fam+'_'+logger]=stats(scores,[eps[(fam,n)].mean() for n in P]);print('SC',fam,logger,round(time.time()-t),flush=True)
 pd.DataFrame(scrows).to_csv(O/'sc_validation.csv',index=False);(O/'sc_summary.json').write_text(json.dumps(scsum,indent=2))
 manifest={'training_seed':42,'dkt_epochs':20,'n_train_students':len(trids),'n_heldout_students':len(students)-len(trids),'elapsed_seconds':time.time()-t,'assistments_sha256':hashlib.sha256((B/'data/processed/assistments_interactions.csv').read_bytes()).hexdigest(),'dkt_training_code_sha256':hashlib.sha256((B/'src/baselines/dkt.py').read_bytes()).hexdigest(),'other_checkpoints':{n:hashlib.sha256((B/'results'/n).read_bytes()).hexdigest() for n in ['dkvmn_sim.pt','sakt_sim.pt','akt_sim.pt','dkt_forget_sim.pt']}}
 (O/'panel_manifest.json').write_text(json.dumps(manifest,indent=2));print('DONE',time.time()-t,flush=True)
