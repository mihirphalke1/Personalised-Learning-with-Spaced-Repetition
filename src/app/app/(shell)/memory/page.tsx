'use client';
import { useState, useMemo } from 'react';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS, CategoryScale, LinearScale, PointElement,
  LineElement, Title, Tooltip, Filler,
} from 'chart.js';
import { CONCEPTS, type Concept } from '@/data/concepts';
import { forgettingCurve, masteryColor, masteryBucket } from '@/lib/memory';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Filler);

const MOCK_REVIEWS: Record<string, number[]> = {
  'lin-alg':     [1, 6, 14, 25],
  'calculus':    [2, 9, 18],
  'prob':        [3, 10, 21],
  'info-theory': [4, 12],
  'lin-reg':     [1, 5, 13, 22],
  'log-reg':     [2, 8, 17],
  'svm':         [3, 11],
  'trees':       [4, 12, 24],
  'ensembles':   [5, 13],
  'kmeans':      [3, 10, 19],
  'pca':         [5, 14],
  'gmm':         [6, 17],
  'perceptron':  [2, 7, 16, 27],
  'backprop':    [3, 10, 20],
  'cnn':         [5, 14],
  'rnn':         [7, 18],
  'transformer': [],
  'loss':        [2, 8, 17],
  'regular':     [4, 12],
  'cv':          [3, 9, 20],
  'bias-var':    [4, 12, 22],
  'knn':         [],
};

const DAYS = Array.from({ length: 61 }, (_, i) => i);

export default function MemoryPage() {
  const defaultConcept = CONCEPTS.find(c => c.nextReview <= 0 && c.mastery != null) || CONCEPTS[0];
  const [selectedId, setSelectedId] = useState(defaultConcept.id);
  const [search, setSearch] = useState('');
  const [stability, setStability] = useState(defaultConcept.stability || 5);
  const [difficulty, setDifficulty] = useState(defaultConcept.difficulty || 0.5);
  const [decayFactor, setDecayFactor] = useState(1.0);

  const concept = CONCEPTS.find(c => c.id === selectedId) || CONCEPTS[0];

  const handleSelect = (c: Concept) => {
    setSelectedId(c.id);
    setStability(c.stability || 1);
    setDifficulty(c.difficulty);
    setDecayFactor(1.0);
  };

  const filteredConcepts = useMemo(() => {
    const s = search.toLowerCase();
    return s ? CONCEPTS.filter(c => c.name.toLowerCase().includes(s)) : CONCEPTS;
  }, [search]);

  const clusterGroups = useMemo(() => {
    const order = ['Foundations', 'Supervised', 'Unsupervised', 'Neural Networks', 'Evaluation'];
    const grouped: Record<string, Concept[]> = {};
    for (const c of filteredConcepts) { (grouped[c.cluster] = grouped[c.cluster] || []).push(c); }
    return order.filter(cl => grouped[cl]).map(cl => ({ name: cl, items: grouped[cl] }));
  }, [filteredConcepts]);

  const retrievabilityNow = useMemo(() =>
    concept.lastReviewed != null ? forgettingCurve(stability * decayFactor, concept.lastReviewed) : 0,
    [concept.lastReviewed, stability, decayFactor]
  );

  const chartData = useMemo(() => ({
    labels: DAYS.map(d => d === 0 ? '0' : d % 10 === 0 ? String(d) : ''),
    datasets: [
      {
        label: 'Retrievability',
        data: DAYS.map(d => forgettingCurve(stability * decayFactor, d)),
        borderColor: 'var(--accent)',
        backgroundColor: 'oklch(95% 0.03 38 / 0.15)',
        borderWidth: 1.5,
        fill: true,
        pointRadius: 0,
        tension: 0.3,
      },
      {
        label: 'Threshold',
        data: DAYS.map(() => 0.7),
        borderColor: 'var(--ink-4)',
        borderWidth: 1,
        borderDash: [4, 4],
        pointRadius: 0,
        fill: false,
      },
    ],
  }), [stability, decayFactor]);

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false as const,
    scales: {
      x: {
        grid: { color: 'rgba(29,26,22,0.06)' },
        ticks: { font: { family: 'var(--f-mono)', size: 10 }, color: 'var(--ink-3)' },
      },
      y: {
        min: 0, max: 1,
        grid: { color: 'rgba(29,26,22,0.06)' },
        ticks: { font: { family: 'var(--f-mono)', size: 10 }, color: 'var(--ink-3)', stepSize: 0.25 },
      },
    },
    plugins: {
      legend: { display: false },
      tooltip: { enabled: false },
    },
  };

  const reviews = MOCK_REVIEWS[concept.id] || [];

  return (
    <main className="main page-fade" style={{ maxWidth: 'none', padding: 0, display: 'flex', minHeight: '100vh' }}>
      {/* Left sidebar */}
      <div style={{ width: 240, borderRight: '1px solid var(--rule)', background: 'var(--bg)', padding: '28px 16px', display: 'flex', flexDirection: 'column', gap: 16, overflowY: 'auto', height: '100vh', position: 'sticky', top: 0 }}>
        <div>
          <div className="eyebrow" style={{ marginBottom: 8 }}>MODULE 06 — MEMORY</div>
          <input
            type="text" placeholder="Search concepts…"
            value={search} onChange={e => setSearch(e.target.value)}
            style={{ width: '100%', background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 6, padding: '8px 10px', fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--ink)', outline: 'none' }}
          />
        </div>
        {clusterGroups.map(g => (
          <div key={g.name}>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 9.5, letterSpacing: '0.16em', textTransform: 'uppercase', color: 'var(--ink-4)', marginBottom: 6 }}>{g.name}</div>
            {g.items.map(c => (
              <div key={c.id}
                onClick={() => handleSelect(c)}
                style={{
                  display: 'flex', alignItems: 'center', gap: 8,
                  padding: '6px 8px', borderRadius: 5, cursor: 'pointer',
                  background: c.id === selectedId ? 'var(--accent-bg)' : 'transparent',
                  color: c.id === selectedId ? 'var(--accent-2)' : 'var(--ink-2)',
                  fontSize: 12.5, transition: 'background 120ms',
                }}>
                <span style={{ width: 6, height: 6, borderRadius: '50%', background: masteryColor(c.mastery), flexShrink: 0 }} />
                {c.name}
              </div>
            ))}
          </div>
        ))}
      </div>

      {/* Main area */}
      <div style={{ flex: 1, padding: '36px 48px 80px', minWidth: 0 }}>
        <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 6 }}>{concept.cluster}</div>
        <h1 style={{ fontFamily: 'var(--f-display)', fontSize: 28, fontWeight: 400, letterSpacing: '-0.01em', margin: '0 0 4px' }}>{concept.name}</h1>

        {/* Stat chips */}
        <div style={{ display: 'flex', gap: 12, marginBottom: 32, marginTop: 20, flexWrap: 'wrap' }}>
          {[
            { label: 'Stability', val: `${stability.toFixed(1)} days` },
            { label: 'Difficulty', val: `${Math.round(difficulty * 100)}%` },
            { label: 'Retrievability now', val: concept.lastReviewed != null ? `${Math.round(retrievabilityNow * 100)}%` : '—' },
          ].map(chip => (
            <div key={chip.label} style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '14px 18px', minWidth: 120 }}>
              <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10, letterSpacing: '0.12em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 6 }}>{chip.label}</div>
              <div style={{ fontFamily: 'var(--f-display)', fontSize: 24, lineHeight: 1 }}>{chip.val}</div>
            </div>
          ))}
        </div>

        {/* Sliders */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16, marginBottom: 32, maxWidth: 480 }}>
          {[
            { label: 'Stability', val: stability, min: 1, max: 30, step: 1, set: setStability, fmt: (v: number) => `${v} days` },
            { label: 'Difficulty', val: difficulty, min: 0.1, max: 1.0, step: 0.05, set: setDifficulty, fmt: (v: number) => `${Math.round(v * 100)}%` },
            { label: 'Decay factor', val: decayFactor, min: 0.5, max: 3.0, step: 0.1, set: setDecayFactor, fmt: (v: number) => v.toFixed(1) },
          ].map(s => (
            <div key={s.label}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                <span style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--ink-3)' }}>{s.label}</span>
                <span style={{ fontFamily: 'var(--f-mono)', fontSize: 11, color: 'var(--accent-2)' }}>{s.fmt(s.val)}</span>
              </div>
              <input type="range" min={s.min} max={s.max} step={s.step}
                value={s.val}
                onChange={e => s.set(Number(e.target.value))}
                style={{ width: '100%', accentColor: 'var(--accent)' }}
              />
            </div>
          ))}
        </div>

        {/* Forgetting curve chart */}
        <div style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '20px 24px', marginBottom: 24 }}>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
            <span>Forgetting Curve · R(t) = e^(−t / S)</span>
            <span style={{ color: 'var(--ink-4)' }}>S = {(stability * decayFactor).toFixed(1)} days</span>
          </div>
          <div style={{ height: 200 }}>
            <Line data={chartData} options={chartOptions} />
          </div>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10, color: 'var(--ink-4)', marginTop: 8, letterSpacing: '0.04em' }}>
            <span style={{ color: 'var(--ink-3)' }}>— — —</span> Review threshold at R = 0.70
          </div>
        </div>

        {/* Review history */}
        {reviews.length > 0 && (
          <div style={{ background: 'var(--panel)', border: '1px solid var(--rule)', borderRadius: 8, padding: '20px 24px', marginBottom: 24 }}>
            <div style={{ fontFamily: 'var(--f-mono)', fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--ink-3)', marginBottom: 16 }}>Review History</div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 0, position: 'relative' }}>
              <div style={{ position: 'absolute', top: '50%', left: 0, right: 0, height: 1, background: 'var(--rule)' }} />
              <div style={{ display: 'flex', gap: 24, position: 'relative', zIndex: 1 }}>
                {reviews.map((d, i) => (
                  <div key={i} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6 }}>
                    <div style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--accent)', border: '2px solid var(--bg)' }} />
                    <span style={{ fontFamily: 'var(--f-mono)', fontSize: 9.5, color: 'var(--ink-3)', whiteSpace: 'nowrap' }}>{d}d ago</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Formula */}
        <div style={{ background: 'var(--panel-2)', border: '1px solid var(--rule)', borderRadius: 6, padding: '14px 18px', fontFamily: 'var(--f-mono)', fontSize: 12, color: 'var(--ink-2)', letterSpacing: '0.04em' }}>
          R(t) = e^(−t / S) &nbsp;&nbsp; where S = stability × decay factor = {(stability * decayFactor).toFixed(2)}
        </div>
      </div>
    </main>
  );
}
