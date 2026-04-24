import { CONCEPTS } from '@/data/concepts';
import { EDGES_TUPLE } from '@/data/edges';

export function conceptById(id: string) {
  return CONCEPTS.find(c => c.id === id) ?? null;
}

export function prereqsOf(id: string): string[] {
  return EDGES_TUPLE.filter(([, b]) => b === id).map(([a]) => a);
}

export function dependentsOf(id: string): string[] {
  return EDGES_TUPLE.filter(([a]) => a === id).map(([, b]) => b);
}

export function cascadeFrom(id: string): Set<string> {
  const seen = new Set<string>();
  const stack = [id];
  while (stack.length) {
    const n = stack.pop()!;
    for (const d of dependentsOf(n)) {
      if (!seen.has(d)) { seen.add(d); stack.push(d); }
    }
  }
  return seen;
}

export function clusterColor(k: string): string {
  const map: Record<string, string> = {
    'Foundations':      'oklch(48% 0.08 250)',
    'Supervised':       'oklch(50% 0.10 38)',
    'Unsupervised':     'oklch(50% 0.10 145)',
    'Neural Networks':  'oklch(48% 0.10 320)',
    'Evaluation':       'oklch(50% 0.08 80)',
  };
  return map[k] ?? 'var(--ink-3)';
}

export const CLUSTER_COLORS: Record<string, string> = {
  'Foundations':     'oklch(68% 0.08 90)',
  'Supervised':      'oklch(60% 0.10 220)',
  'Unsupervised':    'oklch(60% 0.11 300)',
  'Neural Networks': 'oklch(58% 0.12 30)',
  'Evaluation':      'oklch(55% 0.08 180)',
};

export function forceLayout(): Record<string, [number, number]> {
  return {
    'lin-alg':     [180, 200],
    'calculus':    [140, 360],
    'prob':        [180, 510],
    'info-theory': [260, 600],
    'lin-reg':     [380, 240],
    'log-reg':     [420, 380],
    'svm':         [380, 510],
    'trees':       [560, 600],
    'ensembles':   [680, 600],
    'knn':         [560, 130],
    'kmeans':      [620, 200],
    'pca':         [500, 130],
    'gmm':         [720, 290],
    'perceptron':  [580, 380],
    'backprop':    [700, 430],
    'cnn':         [820, 350],
    'rnn':         [860, 480],
    'transformer': [930, 410],
    'loss':        [800, 580],
    'regular':     [720, 530],
    'cv':          [880, 600],
    'bias-var':    [820, 470],
  };
}

export function treeLayout(): Record<string, [number, number]> {
  const cols = ['Foundations', 'Supervised', 'Unsupervised', 'Neural Networks', 'Evaluation'];
  const out: Record<string, [number, number]> = {};
  cols.forEach((cl, ci) => {
    const items = CONCEPTS.filter(c => c.cluster === cl);
    const x = 100 + ci * 200;
    items.forEach((c, i) => { out[c.id] = [x, 120 + i * 95]; });
  });
  return out;
}
