"""Re-score retained fitted models without retraining or rewriting prior results."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import roc_auc_score
B=Path(__file__).resolve().parents[2];sys.path.insert(0,str(B));O=B/'results/figure_table_audit_20260926'
from src.memory.memory_model import MemoryModel,MemoryParams,_build_concept_stats
from src.baselines.gmt_srs import GMTScheduler
from src.evaluation.harness import EvaluationHarness
from scripts.fit_duolingo import eval_heldout,_eval_labels
if __name__=='__main__':
 torch.set_num_threads(2);rows=[]
 df=pd.read_csv(B/'data/processed/assistments_interactions.csv');df.timestamp=pd.to_datetime(df.timestamp,utc=True);ids=np.sort(df.student_id.unique());train=df[df.student_id.isin(ids[:int(.8*len(ids))])];test=df[~df.student_id.isin(ids[:int(.8*len(ids))])];cs=_build_concept_stats(train)
 ck=torch.load(B/'results/gat_encoder.pt',map_location='cpu',weights_only=False);emb=ck['embeddings'].numpy();mp={v:i for i,v in enumerate(ck['node_labels'])};params=json.loads((B/'results/memory_params_v6.json').read_text())
 for n,par in [('v5-default',{}),('fitted',params)]:
  for lam in [0,.05]:
   m=MemoryModel(cs,MemoryParams(**par));
   if lam:GMTScheduler(m,emb,mp,transfer_lambda=lam);m._params.transfer_lambda=lam
   r=EvaluationHarness(m).evaluate(test,output_path=O/f'assist_{n}_{lam}_prediction.csv');rows.append({'dataset':'ASSISTments','model':n,'lambda':lam,'auc':r.auc_roc,'n':r.n_test_interactions});print(rows[-1],flush=True)
 df=pd.read_csv(B/'data/processed/duolingo_interactions.csv');df.timestamp=pd.to_datetime(df.timestamp,utc=True);ids=np.sort(df.student_id.unique());train=df[df.student_id.isin(ids[:int(.8*len(ids))])];test=df[df.student_id.isin(ids[int(.8*len(ids)):][:3000])];cs=_build_concept_stats(train);prior={n:s.mean_accuracy for n,s in cs.items()};gp=float(train.correct.mean());params=json.loads((B/'results/memory_params_duolingo_v6.json').read_text());params.update(rt_weight=0.,transfer_lambda=0.)
 R,y,w=eval_heldout(MemoryModel(cs,MemoryParams(**params)),test,prior,gp);pp=np.array([prior.get(n,gp) for n in _eval_labels(test)]);pd.DataFrame({'correct':y,'memory':R,'prior':pp,'warm':w}).to_csv(O/'duolingo_aux_predictions.csv',index=False)
 for n,p in [('fitted(rescaled)',R),('difficulty-prior',pp)]:rows.append({'dataset':'Duolingo','model':n,'auc':roc_auc_score(y,p),'n':len(y)});print(rows[-1],flush=True)
 (O/'aux_models.json').write_text(json.dumps(rows,indent=2))
