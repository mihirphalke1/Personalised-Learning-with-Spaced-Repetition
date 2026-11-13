"""Rebuild ACT-R outcomes with learner RNG seeded before ability is sampled."""
from __future__ import annotations

import hashlib
import json
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

B=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B))
from scripts import _sim_common as sim
from scripts.review_revision.seed_policy import OUT,SEEDS,METHODS,CommonArgmin,model_instance,wrapper
from ablations.simcore import make_family_learner
from src.baselines.sm2 import SM2Scheduler
from src.baselines.fsrs import FSRSScheduler
from src.baselines.hlr import HLRScheduler
from src.baselines.leitner import LeitnerScheduler
from src.baselines.karl import KARLScheduler
from src.baselines.gmt_srs import GMTScheduler
from src.memory.memory_model import MemoryModel,MemoryParams

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baselines-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    art=sim.load_artifacts()
    df,cs,labels,emb,graph_mapping,load_est=art
    mapping={v:i for i,v in enumerate(sorted(df.concept_label.unique()))}
    assert mapping==graph_mapping
    students=np.sort(df.student_id.unique())
    train=df[df.student_id.isin(students[:int(.8*len(students))])]
    theta=HLRScheduler.fit(train).theta
    models={}
    if not args.baselines_only:
        for name in METHODS:
            for seed in SEEDS:
                ck=OUT/f'{name.lower()}_seed{seed}.pt'
                assert ck.exists(),ck
                model=model_instance(name,len(mapping))
                model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
                models[(name,seed)]=model.eval()
    def gmt():
        return GMTScheduler(MemoryModel(cs,MemoryParams(transfer_lambda=.05)),
                            emb,mapping,transfer_lambda=.05,
                            spacing_k=3,spacing_penalty=.3)
    def baseline(name):
        if name=='SM-2':return SM2Scheduler.from_concept_stats(cs)
        if name=='FSRS':return FSRSScheduler.from_concept_stats(cs)
        if name=='Leitner':return LeitnerScheduler()
        if name=='HLR':return HLRScheduler(theta.copy())
        if name=='KARL':return KARLScheduler.build(train)
        raise KeyError(name)
    schedule={'SM-2':1,'HLR':2,'KARL':3,'DKT':4,'DKVMN':5,
              'GMT-SRS':6,'FSRS':7,'SAKT':8,'AKT':9,'Leitner':10}
    for budget in [20,40,80]:
        sim.MAX_STEPS=budget
        for name in ['SM-2','HLR','KARL','FSRS','Leitner']:
            path=OUT/f'F3_{budget}_{name}_episodes.npy'
            if path.exists():continue
            _,ep=sim.run_sim(baseline(name),make_family_learner('F3',art),
                             load_est,labels,sched_seed=schedule[name])
            np.save(path,np.asarray(ep))
            print('F3',budget,name,flush=True)
        for mode in ['native','common']:
            path=(OUT/f'F3_{budget}_gmt_native_episodes.npy' if mode=='native'
                  else OUT/('F3_gmt_common_policy_episodes.npy' if budget==40
                            else f'F3_{budget}_gmt_common_policy_episodes.npy'))
            if path.exists():continue
            scheduler=gmt() if mode=='native' else CommonArgmin(gmt())
            _,ep=sim.run_sim(scheduler,make_family_learner('F3',art),
                             load_est,labels,sched_seed=6)
            np.save(path,np.asarray(ep))
            print('F3',budget,'GMT',mode,flush=True)
        if args.baselines_only:continue
        for name in METHODS:
            for seed in (SEEDS if budget==40 else (42,)):
                scheduler=wrapper(name,models[(name,seed)],mapping)
                _,ep=sim.run_sim(scheduler,make_family_learner('F3',art),
                                 load_est,labels,sched_seed=schedule[name])
                path=(OUT/f'F3_{name.lower()}_seed{seed}_episodes.npy' if budget==40
                      else OUT/f'F3_{budget}_{name.lower()}_seed42_episodes.npy')
                np.save(path,np.asarray(ep))
                print('F3',budget,name,seed,flush=True)
    (OUT/'f3_seed_order_manifest.json').write_text(json.dumps({
        'protocol':'ACT-R learner RNG set before reset; ability sampled after seeding',
        'n_episodes':100,'budgets':[20,40,80],'training_seeds':SEEDS,
        'sim_common_sha256':hashlib.sha256((B/'scripts/_sim_common.py').read_bytes()).hexdigest(),
        'simcore_sha256':hashlib.sha256((B/'ablations/simcore.py').read_bytes()).hexdigest(),
    },indent=2))
    print('F3 REBUILD COMPLETE',flush=True)

if __name__=='__main__':main()
