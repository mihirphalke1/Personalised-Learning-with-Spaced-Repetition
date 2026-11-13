"""Assemble the common-policy panel and three-seed sensitivity results."""
from __future__ import annotations

import itertools
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

B = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(B))
from scripts import _sim_common as sim
from scripts.review_revision.panel import stats
from scripts.review_revision.seed_policy import (
    B, OLD, OUT, FAMILIES, METHODS, SEEDS, CommonArgmin,
    model_instance, wrapper,
)
from ablations.simcore import make_family_learner
from src.baselines.dkt_forget import DKTForgetScheduler
from src.baselines.spacing_policy import SpacingPolicyScheduler
from pykt.models.dkt_forget import DKTForget

PANEL = ['SM-2', 'HLR', 'KARL', 'DKT', 'DKVMN', 'GMT-SRS',
         'FSRS', 'SAKT', 'AKT', 'Leitner']
DEEP = ['DKT', 'DKVMN', 'SAKT', 'AKT']
FAMILY_NAMES = {'F1': 'Stability & difficulty', 'F2': 'BKT', 'F3': 'ACT-R'}


def load_checkpoint(name, seed, n, mapping):
    model = model_instance(name, n)
    model.load_state_dict(torch.load(OUT / f'{name.lower()}_seed{seed}.pt',
                                      map_location='cpu', weights_only=True))
    return model.eval()


def main():
    torch.set_num_threads(2)
    old = pd.read_csv(OLD / 'panel_budgets.csv')
    old_auc = json.loads((OLD / 'prediction_auc.json').read_text())
    art = sim.load_artifacts()
    df, cs, labels, emb, mapping, load_est = art
    label_to_idx = {v:i for i,v in enumerate(sorted(df.concept_label.unique()))}
    seed_auc = {}
    for name in DEEP:
        for seed in SEEDS:
            z = pd.read_csv(OUT / f'{name.lower()}_seed{seed}_prediction.csv')
            seed_auc[(name, seed)] = float(roc_auc_score(z.correct, z.R_pred))
    rows = []
    rng = np.random.default_rng(42)
    for family in FAMILIES:
        for budget in [20, 40, 80]:
            for name in PANEL:
                if name in DEEP:
                    if budget != 40:
                        f = OUT / f'{family}_{budget}_{name.lower()}_seed42_episodes.npy'
                        if not f.exists():
                            sim.MAX_STEPS = budget
                            model = load_checkpoint(name, 42, len(label_to_idx), label_to_idx)
                            _, eps = sim.run_sim(wrapper(name, model, label_to_idx),
                                make_family_learner(family, art), load_est, labels,
                                sched_seed=METHODS.index(name)+1)
                            np.save(f, np.asarray(eps))
                    else:
                        f = OUT / f'{family}_{name.lower()}_seed42_episodes.npy'
                    eps = np.load(f)
                    auc = seed_auc[(name, 42)]
                elif name == 'GMT-SRS':
                    f = OUT / (f'{family}_gmt_common_policy_episodes.npy' if budget == 40
                               else f'{family}_{budget}_gmt_common_policy_episodes.npy')
                    if not f.exists():
                        from scripts.review_revision.seed_policy import GMTScheduler, MemoryModel, MemoryParams
                        sim.MAX_STEPS = budget
                        gmt = GMTScheduler(MemoryModel(cs, MemoryParams(transfer_lambda=.05)),
                                           emb, label_to_idx, transfer_lambda=.05,
                                           spacing_k=3, spacing_penalty=.3)
                        _, ep = sim.run_sim(CommonArgmin(gmt), make_family_learner(family, art),
                                            load_est, labels, sched_seed=6)
                        np.save(f, np.asarray(ep))
                    eps = np.load(f)
                    auc = old_auc[name]
                else:
                    key = old[(old.family == family) & (old.budget == budget)
                              & (old.method == name)]
                    assert len(key) == 1
                    f = (OUT if family == 'F3' else OLD) / f'{family}_{budget}_{name}_episodes.npy'
                    eps = np.load(f)
                    auc = old_auc[name]
                assert eps.shape == (100,) and np.isfinite(eps).all()
                ci = np.quantile(eps[rng.integers(100, size=(10000, 100))].mean(1),
                                 [.025, .975])
                rows.append({'family': family, 'budget': budget, 'method': name,
                             'auc': auc, 'retention': float(eps.mean()),
                             'lo': float(ci[0]), 'hi': float(ci[1]),
                             'episode_path': str(f.relative_to(B.parent))})
    panel = pd.DataFrame(rows)
    panel.to_csv(OUT / 'panel_budgets.csv', index=False)
    summary = {}
    sensitivity = []
    for family in FAMILIES:
        q = panel[(panel.family == family) & (panel.budget == 40)].set_index('method').loc[PANEL]
        episodes = [np.load(B.parent / q.loc[name, 'episode_path']) for name in PANEL]
        result = stats(q.auc.values, q.retention.values, episodes)
        result['without_gmt'] = float(spearmanr(q.drop('GMT-SRS').auc,
                                                q.drop('GMT-SRS').retention).statistic)
        for group, members in [('deep', DEEP), ('nondeep', [x for x in PANEL if x not in DEEP])]:
            result[group] = stats(q.loc[members].auc.values, q.loc[members].retention.values)
        native_path = (OUT / 'F3_40_gmt_native_episodes.npy' if family == 'F3'
                       else OLD / f'{family}_40_GMT-SRS_episodes.npy')
        common_eps = np.load(OUT / f'{family}_gmt_common_policy_episodes.npy')
        native_eps = np.load(native_path)
        delta = common_eps - native_eps
        boot = delta[rng.integers(100, size=(10000, 100))].mean(1)
        result['gmt_policy'] = {
            'native': float(native_eps.mean()), 'common': float(common_eps.mean()),
            'common_minus_native': float(delta.mean()),
            'paired_learner_ci': np.quantile(boot, [.025, .975]).tolist(),
        }
        for combination in itertools.product(SEEDS, repeat=len(DEEP)):
            setting = dict(zip(DEEP, combination))
            z = q.copy()
            for name, seed in setting.items():
                z.loc[name, 'auc'] = seed_auc[(name, seed)]
                z.loc[name, 'retention'] = float(np.load(
                    OUT / f'{family}_{name.lower()}_seed{seed}_episodes.npy').mean())
            sensitivity.append({'family': family,
                                'seeds': '-'.join(map(str, combination)),
                                'rho_common_ten': float(spearmanr(z.auc, z.retention).statistic),
                                'rho_without_gmt_nine': float(spearmanr(
                                    z.drop('GMT-SRS').auc, z.drop('GMT-SRS').retention).statistic)})
        rhos = [x['rho_common_ten'] for x in sensitivity if x['family'] == family]
        result['seed_combination_range'] = [float(min(rhos)), float(max(rhos))]
        result['seed_combinations_negative'] = int(sum(x < 0 for x in rhos))
        result['seed_combinations_total'] = len(rhos)
        summary[family] = result
    pd.DataFrame(sensitivity).to_csv(OUT / 'seed_combinations.csv', index=False)
    (OUT / 'panel_summary.json').write_text(json.dumps(summary, indent=2))
    method_rows = []
    for name in DEEP:
        for seed in SEEDS:
            for family in FAMILIES:
                ep = np.load(OUT / f'{family}_{name.lower()}_seed{seed}_episodes.npy')
                method_rows.append({'method': name, 'seed': seed, 'family': family,
                                    'auc': seed_auc[(name, seed)],
                                    'retention': float(ep.mean())})
    pd.DataFrame(method_rows).to_csv(OUT / 'deep_seed_results.csv', index=False)
    # Recalculate the F1 spacing control with the same seed-42 checkpoints as
    # the primary panel. Other six methods retain their common-policy results.
    sim.MAX_STEPS = 40
    forget_ck = torch.load(B / 'results/dkt_forget_sim.pt',
                           map_location='cpu', weights_only=False)
    gap_cfg = forget_ck['gap_cfg']
    forget_model = DKTForget(num_c=len(label_to_idx), **gap_cfg,
                             emb_size=64, dropout=.2, emb_type='qid')
    forget_model.load_state_dict(forget_ck['state'])
    forget_model.eval()
    deep_models = {name: load_checkpoint(name, 42, len(label_to_idx), label_to_idx)
                   for name in DEEP}
    def make(name):
        if name == 'DKT-Forget':
            return DKTForgetScheduler(forget_model, label_to_idx, gap_cfg,
                                      device=torch.device('cpu'))
        return wrapper(name, deep_models[name], label_to_idx)
    fair = {}
    native_forget = float(np.mean(np.load(OLD / 'F1_40_DKT-Forget_episodes.npy'))) if (
        OLD / 'F1_40_DKT-Forget_episodes.npy').exists() else float(sim.run_sim(
            make('DKT-Forget'), make_family_learner('F1', art), load_est, labels,
            sched_seed=11)[0]['avg_final_retention'])
    for j, name in enumerate(DEEP + ['DKT-Forget'], 1):
        f = OUT / f'F1_spacing_{name.lower()}_episodes.npy'
        if not f.exists():
            _, ep = sim.run_sim(SpacingPolicyScheduler(make(name), 3, .3),
                                make_family_learner('F1', art), load_est, labels,
                                sched_seed=j)
            np.save(f, np.asarray(ep))
        fair[name] = float(np.load(f).mean())
    base = panel[(panel.family == 'F1') & (panel.budget == 40)].set_index('method').loc[PANEL]
    fair_names = PANEL + ['DKT-Forget']
    fair_auc = [base.loc[x, 'auc'] if x != 'DKT-Forget' else old_auc[x]
                for x in fair_names]
    fair_retention = [fair[x] if x in fair else float(base.loc[x, 'retention'])
                      for x in fair_names]
    fair_summary = stats(fair_auc, fair_retention)
    keep = [x for x in fair_names if x != 'GMT-SRS']
    fair_summary.update({
        'without_gmt': float(spearmanr(
            [fair_auc[fair_names.index(x)] for x in keep],
            [fair_retention[fair_names.index(x)] for x in keep]).statistic),
        'native_forget': native_forget, 'retentions': fair,
        'mean_deep_lift': float(np.mean([
            fair[name] - (native_forget if name == 'DKT-Forget'
                          else float(base.loc[name, 'retention']))
            for name in DEEP + ['DKT-Forget']]))
    })
    (OUT / 'fair_summary.json').write_text(json.dumps(fair_summary, indent=2))
    # Rebuild the model-estimate versus simulator-recall trace with the new
    # seed-42 attention and DKVMN checkpoints.
    traces = []
    for name in DEEP:
        scheduler = make(name)
        learner = make_family_learner('F3', art)
        for ep in range(10):
            sid = 50000 + ep
            draw = np.random.default_rng(20000 + ep)
            learner.rng = np.random.default_rng(120000 + ep)
            learner.reset(student_id=sid)
            seen = draw.choice(labels, size=8, replace=False).tolist()
            for i, label in enumerate(seen):
                timestamp = sim.T0 - timedelta(days=8-i)
                response = learner.respond(label, timestamp)
                scheduler.update(sid, label, response.correct,
                                 response.rt_ms, timestamp)
            for step in range(40):
                timestamp = sim.T0 + timedelta(days=step)
                estimates = {label:scheduler.retrievability(sid, label, timestamp)
                             for label in seen}
                chosen = min(estimates, key=estimates.get)
                truth = {label:learner.retrievability(label, timestamp)
                         for label in seen}
                traces.append({'method':name,'episode':ep,'step':step,
                               'selected_estimate':estimates[chosen],
                               'minimum_estimate':min(estimates.values()),
                               'selected_true_recall':truth[chosen],
                               'minimum_true_recall':min(truth.values())})
                response = learner.respond(chosen, timestamp)
                scheduler.update(sid, chosen, response.correct,
                                 response.rt_ms, timestamp)
    trace = pd.DataFrame(traces)
    assert len(trace) == 1600 and np.allclose(
        trace.selected_estimate, trace.minimum_estimate)
    trace.to_csv(OUT / 'selection_trace.csv', index=False)
    print('SUMMARY', {f: (summary[f]['rho'], summary[f]['seed_combination_range'],
                           summary[f]['gmt_policy']) for f in FAMILIES}, flush=True)


if __name__ == '__main__':
    main()
