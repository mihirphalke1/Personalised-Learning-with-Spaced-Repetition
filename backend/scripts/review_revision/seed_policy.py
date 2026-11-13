"""Training-seed and GMT-SRS policy sensitivity for the manuscript panel.

Outputs are isolated from the September 25 review results. Re-running this
script resumes from saved checkpoints and per-model outcome arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

B = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(B))
from scripts import _sim_common as sim
from ablations.simcore import make_family_learner
from src.baselines.akt import AKTScheduler, train_akt
from src.baselines.dkt import DKTModel, DKTScheduler, train_dkt
from src.baselines.dkvmn import DKVMNScheduler, train_dkvmn
from src.baselines.gmt_srs import GMTScheduler
from src.baselines.sakt import SAKTScheduler, train_sakt
from src.evaluation.harness import EvaluationHarness
from src.memory.memory_model import MemoryModel, MemoryParams
from pykt.models.akt import AKT
from pykt.models.dkvmn import DKVMN
from pykt.models.sakt import SAKT

OLD = B / 'results/review_revision_20260925'
OUT = B / 'results/seed_policy_20260926'
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44)
METHODS = ('DKT', 'DKVMN', 'SAKT', 'AKT')
FAMILIES = ('F1', 'F2', 'F3')
WRAPPERS = {'DKT': DKTScheduler, 'DKVMN': DKVMNScheduler,
            'SAKT': SAKTScheduler, 'AKT': AKTScheduler}
TRAINERS = {'DKT': train_dkt, 'DKVMN': train_dkvmn,
            'SAKT': train_sakt, 'AKT': train_akt}


def model_instance(name: str, n: int):
    if name == 'DKT':
        return DKTModel(n, 128, .2)
    if name == 'DKVMN':
        return DKVMN(num_c=n, dim_s=50, size_m=20, dropout=.2, emb_type='qid')
    if name == 'SAKT':
        return SAKT(num_c=n, seq_len=200, emb_size=64, num_attn_heads=8,
                    dropout=.2, emb_type='qid')
    return AKT(n_question=n, n_pid=0, d_model=64, n_blocks=2, dropout=.2,
               num_attn_heads=8, kq_same=1, emb_type='qid')


def fit_or_load(name, seed, train, mapping, n):
    ck = OUT / f'{name.lower()}_seed{seed}.pt'
    if not ck.exists():
        if name == 'DKT' and seed == 42:
            source = OLD / 'dkt_next_response_seed42.pt'
            assert source.exists()
            ck.write_bytes(source.read_bytes())
            print(f'REUSE corrected DKT seed 42 {ck}', flush=True)
        else:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            start = time.perf_counter()
            model = TRAINERS[name](train, mapping, n_concepts=n, n_epochs=20,
                                   device=torch.device('cpu'))
            torch.save(model.state_dict(), ck)
            print(f'TRAIN {name} seed {seed} {time.perf_counter()-start:.1f}s', flush=True)
    model = model_instance(name, n)
    model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True))
    return model.eval(), ck


def wrapper(name, model, mapping):
    return WRAPPERS[name](model, mapping, device=torch.device('cpu'))


class CommonArgmin:
    """Expose GMT recall estimates without its native select method."""
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def retrievability(self, student_id, concept_label, at_time):
        return self.scheduler.retrievability(student_id, concept_label, at_time)

    def update(self, *args):
        return self.scheduler.update(*args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--policy-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    sim.MAX_STEPS = 40
    art = sim.load_artifacts()
    df, cs, labels, embeddings, graph_mapping, load_est = art
    mapping = {v: i for i, v in enumerate(sorted(df.concept_label.unique()))}
    assert mapping == graph_mapping
    students = np.sort(df.student_id.unique())
    train_ids = students[:int(.8 * len(students))]
    train = df[df.student_id.isin(train_ids)].copy()
    test = df[~df.student_id.isin(train_ids)].copy()
    n = len(mapping)
    names = [args.method] if args.method else METHODS
    seeds = [args.seed] if args.seed is not None else SEEDS
    if not args.policy_only:
        for name in names:
            for seed in seeds:
                model, ck = fit_or_load(name, seed, train, mapping, n)
                pred = OUT / f'{name.lower()}_seed{seed}_prediction.csv'
                if not pred.exists():
                    start = time.perf_counter()
                    EvaluationHarness(wrapper(name, model, mapping),
                                      f'{name} seed {seed}').evaluate(test, output_path=pred)
                    print(f'PRED {name} seed {seed} {time.perf_counter()-start:.1f}s', flush=True)
                for family in FAMILIES:
                    result = OUT / f'{family}_{name.lower()}_seed{seed}_episodes.npy'
                    if not result.exists():
                        start = time.perf_counter()
                        _, episodes = sim.run_sim(wrapper(name, model, mapping),
                            make_family_learner(family, art), load_est, labels,
                            sched_seed=METHODS.index(name)+1)
                        assert len(episodes) == 100
                        np.save(result, np.asarray(episodes))
                        print(f'SIM {family} {name} seed {seed} {time.perf_counter()-start:.1f}s', flush=True)
                manifest = OUT / f'{name.lower()}_seed{seed}_manifest.json'
                manifest.write_text(json.dumps({
                    'method': name, 'seed': seed, 'epochs': 20,
                    'checkpoint_sha256': hashlib.sha256(ck.read_bytes()).hexdigest(),
                    'prediction_sha256': hashlib.sha256(pred.read_bytes()).hexdigest(),
                    'n_train_learners': len(train_ids),
                    'n_heldout_learners': len(students)-len(train_ids),
                    'n_episodes_per_family': 100,
                }, indent=2))
    # Same simulator seeds and learner draws as native GMT-SRS in the original panel.
    def gmt():
        return GMTScheduler(MemoryModel(cs, MemoryParams(transfer_lambda=.05)),
                            embeddings, mapping, transfer_lambda=.05,
                            spacing_k=3, spacing_penalty=.3)
    for family in FAMILIES:
        result = OUT / f'{family}_gmt_common_policy_episodes.npy'
        if not result.exists():
            start = time.perf_counter()
            _, episodes = sim.run_sim(CommonArgmin(gmt()),
                make_family_learner(family, art), load_est, labels, sched_seed=6)
            assert len(episodes) == 100
            np.save(result, np.asarray(episodes))
            print(f'POLICY {family} GMT common {time.perf_counter()-start:.1f}s', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
