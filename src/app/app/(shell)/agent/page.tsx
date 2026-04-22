'use client';
import { useState, useMemo, useEffect } from 'react';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS, CategoryScale, LinearScale, PointElement,
  LineElement, Tooltip, Legend,
} from 'chart.js';
import { CONCEPTS } from '@/data/concepts';
import { forgettingCurve, masteryBucket } from '@/lib/memory';
import { prereqsOf } from '@/lib/graph';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend);

type Action = 'review' | 'introduce_new' | 'reinforce_prereq' | 'interleave_related' | 'defer';
interface LogEntry { step: number; concept: string; action: Action; reward: number; }

const ACTIONS: { key: Action; label: string; desc: string }[] = [
  { key: 'review',            label: 'Review',               desc: 'Practice the current concept' },
  { key: 'introduce_new',     label: 'Introduce New',        desc: 'Move to an unseen concept' },
  { key: 'reinforce_prereq',  label: 'Reinforce Prerequisite', desc: 'Shore up a shaky foundation' },
  { key: 'interleave_related', label: 'Interleave Related',  desc: 'Mix with a related concept' },
  { key: 'defer',             label: 'Defer',                desc: 'Skip and rest' },
];

function rand(lo: number, hi: number) { return lo + Math.random() * (hi - lo); }

function computeReward(action: Action, state: {
  retrievability: number; fatigue: number;
  graphWeakness: number; difficulty: number;
}): number {
  const { retrievability: r, fatigue: f, graphWeakness: gw } = state;
  let base = 0;
  switch (action) {
    case 'review':
      base = r < 0.7 ? rand(0.5, 0.9) : rand(-0.1, 0.05); break;
    case 'introduce_new':
      base = r > 0.75 && f < 0.5 ? rand(0.4, 0.8) : rand(-0.2, -0.05); break;
    case 'reinforce_prereq':
      base = gw > 0.6 ? rand(0.3, 0.7) : rand(0.05, 0.2); break;
    case 'interleave_related':
      base = rand(0.2, 0.4); break;
    case 'defer':
      base = f > 0.7 ? rand(0.3, 0.6) : rand(-0.2, -0.05); break;
  }
  return Math.max(-1, Math.min(1, base + rand(-0.1, 0.1)));
}

function agentPolicy(state: { retrievability: number; fatigue: number; graphWeakness: number }): Action {
  const { retrievability: r, fatigue: f, graphWeakness: gw } = state;
  if (f > 0.7) return 'defer';
  if (r < 0.5 && gw > 0.6) return 'reinforce_prereq';
  if (r < 0.7) return 'review';
  if (r > 0.75 && f < 0.5) return 'introduce_new';
  return 'interleave_related';
}

function sampleConcept() {
  const eligible = CONCEPTS.filter(c => c.mastery != null);
  return eligible[Math.floor(Math.random() * eligible.length)];
}

const ELIGIBLE = CONCEPTS.filter(c => c.mastery != null);

export default function AgentPage() {
  const [concept, setConcept] = useState(() => ELIGIBLE[0]);
  const [step, setStep] = useState(0);
  const [fatigue, setFatigue] = useState(0);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [lastReward, setLastReward] = useState<number | null>(null);
  const [chosenAction, setChosenAction] = useState<Action | null>(null);

  useEffect(() => { setConcept(sampleConcept()); }, []);

  const retrievability = useMemo(() => {
    if (concept.lastReviewed == null) return 0;
    return forgettingCurve(concept.stability, concept.lastReviewed);
  }, [concept]);

  const graphWeakness = useMemo(() => {
    const prereqs = prereqsOf(concept.id);
    if (!prereqs.length) return 0;
    const avg = prereqs.reduce((a, id) => {
      const c = CONCEPTS.find(x => x.id === id);
      return a + (c?.mastery ?? 0);
    }, 0) / prereqs.length;
    return 1 - avg;
  }, [concept]);

  const responsePace = useMemo(() => rand(0.6, 1.0), [step]);

  const state = { retrievability, fatigue, graphWeakness, difficulty: concept.difficulty };

  const takeAction = (action: Action) => {
    const reward = computeReward(action, state);
    const entry: LogEntry = { step: step + 1, concept: concept.name, action, reward };
    setLog(prev => [entry, ...prev]);
    setLastReward(reward);
    setChosenAction(action);
    setStep(s => s + 1);
    setFatigue(f => Math.min(1, f + 0.08));
  };

  const autoStep = () => {
    const action = agentPolicy(state);
    setChosenAction(action);
    takeAction(action);
  };

  const reset = () => {
    setConcept(sampleConcept());
    setStep(0); setFatigue(0); setLog([]); setLastReward(null); setChosenAction(null);
  };

  const cumulative = useMemo(() =>
    log.slice().reverse().reduce((acc, e, i) => { acc.push((acc[i - 1] || 0) + e.reward); return acc; }, [] as number[]),
    [log]
  );

  const chartData = useMemo(() => ({
    labels: log.slice().reverse().map((_, i) => String(i + 1)),
    datasets: [
      {
        label: 'Reward',
        data: log.slice().reverse().map(e => e.reward),
        borderColor: 'var(--accent)',
        backgroundColor: 'transparent',
        borderWidth: 1.5,
        pointRadius: 2,
        yAxisID: 'y',
        tension: 0.3,
      },
      {
        label: 'Cumulative',
        data: cumulative,
        borderColor: 'var(--strong)',
        backgroundColor: 'transparent',
        borderWidth: 1.5,
        pointRadius: 2,
        yAxisID: 'y2',
        tension: 0.3,
      },
    ],
  }), [log, cumulative]);

  const chartOptions = {
    responsive: true, maintainAspectRatio: false,
    animation: false as const,
    scales: {
      x: { grid: { color: 'rgba(29,26,22,0.06)' }, ticks: { font: { family: 'var(--f-mono)', size: 9 }, color: 'var(--ink-3)' } },
      y: { position: 'left' as const, grid: { color: 'rgba(29,26,22,0.06)' }, ticks: { font: { family: 'var(--f-mono)', size: 9 }, color: 'var(--ink-3)' } },
      y2: { position: 'right' as const, grid: { display: false }, ticks: { font: { family: 'var(--f-mono)', size: 9 }, color: 'var(--strong)' } },
    },
    plugins: { legend: { display: false } },
  };

  const stateItems = [
    { label: 'Concept', val: concept.name.split(' ').slice(0, 2).join(' ') },
    { label: 'Retrievability', val: `${Math.round(retrievability * 100)}%` },
    { label: 'Days since review', val: concept.lastReviewed != null ? `${concept.lastReviewed}d` : '—' },
    { label: 'Session fatigue', val: `${Math.round(fatigue * 100)}%` },
    { label: 'Response pace', val: `${Math.round(responsePace * 100)}%` },
    { label: 'Graph weakness', val: `${Math.round(graphWeakness * 100)}%` },
    { label: 'Difficulty', val: `${Math.round(concept.difficulty * 100)}%` },
    { label: 'Stability', val: `${concept.stability}d` },
  ];

  return (
    <main className="main page-fade" style={{ maxWidth: 'none' }}>
      <header className="page-head">
        <div>
          <div className="eyebrow">MODULE 07 — RL SCHEDULING AGENT</div>
          <h1 className="page-title">Agent <em>policy</em></h1>
        </div>
        <div className="page-meta">
          STEP {step} · CUMULATIVE {cumulative[cumulative.length - 1]?.toFixed(2) || '0.00'}<br />
          CONCEPT · {concept.name.toUpperCase()}
        </div>
      </header>

      <div style={{ display: 'grid', gridTemplateColumns: '3fr 2fr', gap: 32 }}>
        {/* Left 60% */}
        <div>
          {/* State card */}
          <div style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '20px 24px', marginBottom: 24 }}>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 16 }}>Current State</div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
              {stateItems.map(item => (
                <div key={item.label} style={{ background: 'var(--bg)', borderRadius: 6, padding: '10px 14px' }}>
                  <div style={{ fontFamily: 'var(--f-mono)', fontSize: 9.5, letterSpacing: '0.12em', textTransform: 'uppercase', color: 'var(--ink-4)', marginBottom: 4 }}>{item.label}</div>
                  <div style={{ fontFamily: 'var(--f-display)', fontSize: 16, color: 'var(--ink)' }}>{item.val}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Actions */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 16 }}>
            {ACTIONS.map(a => (
              <button key={a.key}
                onClick={() => takeAction(a.key)}
                style={{
                  all: 'unset', cursor: 'pointer',
                  background: chosenAction === a.key ? 'var(--accent-bg)' : 'var(--panel)',
                  border: `1px solid ${chosenAction === a.key ? 'var(--accent)' : 'var(--rule)'}`,
                  borderRadius: 8, padding: '14px 16px',
                  transition: 'all 120ms',
                }}>
                <div style={{ fontFamily: 'var(--f-display)', fontSize: 16, marginBottom: 4, color: chosenAction === a.key ? 'var(--accent-2)' : 'var(--ink)' }}>{a.label}</div>
                <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, color: 'var(--ink-3)', letterSpacing: '0.04em' }}>{a.desc}</div>
              </button>
            ))}
          </div>

          <button onClick={autoStep}
            style={{ all: 'unset', cursor: 'pointer', display: 'block', width: '100%', textAlign: 'center', background: 'var(--accent)', color: 'var(--accent-ink)', fontFamily: 'var(--f-mono)', fontSize: 11, letterSpacing: '0.14em', textTransform: 'uppercase', padding: '14px', borderRadius: 6, marginBottom: 24, transition: 'background 120ms' }}>
            Auto-Step (Agent Policy)
          </button>

          {/* Chart */}
          {log.length > 1 && (
            <div style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '20px 24px' }}>
              <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 12, display: 'flex', gap: 16 }}>
                <span>Per-step reward</span>
                <span style={{ color: 'var(--strong)' }}>Cumulative reward</span>
              </div>
              <div style={{ height: 160 }}>
                <Line data={chartData} options={chartOptions} />
              </div>
            </div>
          )}
        </div>

        {/* Right 40% */}
        <div>
          {/* Last reward */}
          <div style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '24px', marginBottom: 16, textAlign: 'center' }}>
            <div style={{ fontFamily: 'var(--f-display)', fontSize: 64, lineHeight: 1, color: lastReward == null ? 'var(--ink-4)' : lastReward >= 0 ? 'var(--strong)' : 'var(--weak)', marginBottom: 8 }}>
              {lastReward == null ? '—' : (lastReward >= 0 ? '+' : '') + lastReward.toFixed(2)}
            </div>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)' }}>LAST REWARD</div>
          </div>

          {/* Stat chips */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 16 }}>
            {[
              { l: 'Steps', v: String(step) },
              { l: 'Cumulative', v: cumulative[cumulative.length - 1]?.toFixed(2) || '0.00' },
              { l: 'Last action', v: chosenAction?.replace('_', ' ') || '—' },
              { l: 'Retrievability', v: `${Math.round(retrievability * 100)}%` },
            ].map(c => (
              <div key={c.l} style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 6, padding: '12px 14px' }}>
                <div style={{ fontFamily: 'var(--f-mono)', fontSize: 9.5, letterSpacing: '0.12em', textTransform: 'uppercase', color: 'var(--ink-4)', marginBottom: 4 }}>{c.l}</div>
                <div style={{ fontFamily: 'var(--f-display)', fontSize: 18 }}>{c.v}</div>
              </div>
            ))}
          </div>

          {/* Episode log */}
          <div style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '16px', maxHeight: 320, overflowY: 'auto' }}>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 10 }}>Episode Log</div>
            {log.length === 0 && (
              <div style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink-4)', letterSpacing: '0.04em', textAlign: 'center', padding: '20px 0' }}>No steps yet.</div>
            )}
            {log.map((e, i) => (
              <div key={i} style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, color: 'var(--ink-2)', padding: '5px 0', borderTop: i > 0 ? '1px solid var(--rule-soft)' : 'none', display: 'grid', gridTemplateColumns: '28px 1fr auto', gap: 8 }}>
                <span style={{ color: 'var(--ink-4)' }}>#{e.step}</span>
                <span style={{ color: 'var(--ink-2)' }}>{e.concept.split(' ').slice(0, 2).join(' ')} · {e.action.replace(/_/g, ' ')}</span>
                <span style={{ color: e.reward >= 0 ? 'var(--strong)' : 'var(--weak)', fontWeight: 500 }}>
                  {e.reward >= 0 ? '+' : ''}{e.reward.toFixed(2)}
                </span>
              </div>
            ))}
          </div>

          <button onClick={reset}
            style={{ all: 'unset', cursor: 'pointer', display: 'block', width: '100%', textAlign: 'center', marginTop: 12, fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.12em', textTransform: 'uppercase', padding: '10px', border: '1px solid var(--rule)', borderRadius: 6, color: 'var(--ink-3)', transition: 'all 120ms' }}>
            Reset episode
          </button>
        </div>
      </div>
    </main>
  );
}
