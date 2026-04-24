import type { Concept } from '@/data/concepts';

export function forgettingCurve(stability: number, days: number): number {
  return Math.exp(-days / Math.max(stability, 0.5));
}

export function retrievability(concept: Concept, daysSinceReview: number): number {
  return forgettingCurve(concept.stability, daysSinceReview);
}

export type MasteryBucket = 'strong' | 'ok' | 'risk' | 'weak' | 'untouched';

export function masteryBucket(m: number | null): MasteryBucket {
  if (m == null) return 'untouched';
  if (m >= 0.75) return 'strong';
  if (m >= 0.55) return 'ok';
  if (m >= 0.40) return 'risk';
  return 'weak';
}

export function masteryColor(m: number | null): string {
  const b = masteryBucket(m);
  const map: Record<MasteryBucket, string> = {
    strong:    'var(--strong)',
    ok:        'var(--ok)',
    risk:      'var(--risk)',
    weak:      'var(--weak)',
    untouched: 'var(--untouched)',
  };
  return map[b];
}

export function masteryBg(m: number | null): string {
  const b = masteryBucket(m);
  const map: Record<MasteryBucket, string> = {
    strong:    'var(--strong-bg)',
    ok:        'var(--ok-bg)',
    risk:      'var(--risk-bg)',
    weak:      'var(--weak-bg)',
    untouched: 'var(--untouched-bg)',
  };
  return map[b];
}

export function dueToday(concepts: Concept[]): Concept[] {
  return concepts.filter(c => c.nextReview <= 0);
}

export function masteredCount(concepts: Concept[]): number {
  return concepts.filter(c => c.mastery != null && c.mastery >= 0.75).length;
}
