'use client';
import { useState, useRef, useMemo, useCallback } from 'react';
import { useRouter } from 'next/navigation';
import { CONCEPTS } from '@/data/concepts';
import { EDGES_TUPLE } from '@/data/edges';
import { masteryColor, masteryBucket } from '@/lib/memory';
import { conceptById, prereqsOf, dependentsOf, cascadeFrom, clusterColor, forceLayout, treeLayout } from '@/lib/graph';

const VB_W = 1000, VB_H = 700;

import GraphSvg, { GraphNode, GraphEdge } from '@/components/GraphSvg';

function DetailPanel({ id, onSelect, onStudy }: { id: string; onSelect: (id: string) => void; onStudy: (id: string) => void }) {
  const c = conceptById(id);
  if (!c) return null;
  const pre = prereqsOf(id).map(conceptById).filter(Boolean) as NonNullable<ReturnType<typeof conceptById>>[];
  const dep = dependentsOf(id).map(conceptById).filter(Boolean) as NonNullable<ReturnType<typeof conceptById>>[];
  const masteryPct = c.mastery == null ? null : Math.round(c.mastery * 100);
  const bucketLabel: Record<string, string> = { strong: 'Strong', ok: 'Stable', risk: 'At-risk', weak: 'Weak', untouched: 'Untouched' };
  const nextLabel = c.lastReviewed == null
    ? 'Not yet scheduled'
    : c.nextReview <= 0 ? `Overdue by ${-c.nextReview}d` : `In ${c.nextReview}d`;

  return (
    <div>
      <div className="d-eyebrow">{c.cluster}</div>
      <h2>{c.name}</h2>
      <div className="d-mastery">
        <div className="row">
          <span className="l">Mastery · {bucketLabel[masteryBucket(c.mastery)]}</span>
          <span className="v" style={{ color: masteryColor(c.mastery) }}>
            {masteryPct == null ? '—' : `${masteryPct}%`}
          </span>
        </div>
        <div className="d-bar">
          <i style={{ width: `${(c.mastery || 0) * 100}%`, background: masteryColor(c.mastery) }} />
        </div>
      </div>
      <div className="d-stats">
        <div className="cell"><div className="l">Stability</div><div className="v">{c.stability}<small>days</small></div></div>
        <div className="cell"><div className="l">Difficulty</div><div className="v">{Math.round(c.difficulty * 100)}<small>/100</small></div></div>
        <div className="cell"><div className="l">Last reviewed</div><div className="v" style={{ fontSize: 16 }}>{c.lastReviewed == null ? '—' : `${c.lastReviewed}d ago`}</div></div>
        <div className="cell"><div className="l">Next review</div><div className="v" style={{ fontSize: 16, color: c.nextReview <= 0 ? 'var(--weak)' : 'var(--ink)' }}>{nextLabel}</div></div>
      </div>
      {pre.length > 0 && (
        <div className="d-section">
          <div className="sl">Builds on</div>
          <div className="d-prereq">
            {pre.map(p => (
              <span key={p.id} className="chip" onClick={() => onSelect(p.id)}>
                <span className="dot" style={{ background: masteryColor(p.mastery) }} />
                {p.name}
              </span>
            ))}
          </div>
        </div>
      )}
      {dep.length > 0 && (
        <div className="d-section">
          <div className="sl">Unlocks · {dep.length} concept{dep.length > 1 ? 's' : ''}</div>
          <div className="d-prereq">
            {dep.map(p => (
              <span key={p.id} className="chip" onClick={() => onSelect(p.id)}>
                <span className="dot" style={{ background: masteryColor(p.mastery) }} />
                {p.name}
              </span>
            ))}
          </div>
        </div>
      )}
      <div className="d-action">
        <button onClick={() => onStudy(id)}>Study this now →</button>
        <div className="meta">3 questions · ~5 min</div>
      </div>
    </div>
  );
}

export default function GraphPage() {
  const router = useRouter();
  const [selected, setSelected] = useState<string | null>('rnn');
  const [hovered, setHovered] = useState<string | null>(null);
  const [layout, setLayout] = useState<'force' | 'tree'>('force');
  const [filter, setFilter] = useState<string | null>(null);
  const [tip, setTip] = useState<{ id: string; x: number; y: number } | null>(null);

  const clusters = useMemo(() => {
    const m: Record<string, number> = {};
    CONCEPTS.forEach(c => { m[c.cluster] = (m[c.cluster] || 0) + 1; });
    return Object.entries(m);
  }, []);

  const positions = useMemo(() => layout === 'tree' ? treeLayout() : forceLayout(), [layout]);
  const cascade = useMemo(() => selected ? cascadeFrom(selected) : new Set<string>(), [selected]);
  const prereqs = useMemo(() => selected ? new Set(prereqsOf(selected)) : new Set<string>(), [selected]);

  const graphNodes = useMemo<GraphNode[]>(() => CONCEPTS.map(c => ({ id: c.id, name: c.name, mastery: c.mastery, cluster: c.cluster })), []);
  const graphEdges = useMemo<GraphEdge[]>(() => EDGES_TUPLE.map(([s, t]) => ({ source: s, target: t, isPrereq: true })), []);

  return (
    <main className="main full page-fade" style={{ maxWidth: 'none', padding: 0 }}>
      <div className="graph-shell">
        <aside className="graph-side">
          <div className="filter-group">
            <h3>Clusters</h3>
            <div className="filter-chip" aria-checked={filter === null}
              onClick={() => setFilter(null)}
              style={{ background: filter === null ? 'var(--panel-2)' : undefined }}>
              <span className="swatch" style={{ background: 'var(--ink-3)' }} />
              All
              <span className="count">{CONCEPTS.length}</span>
            </div>
            {clusters.map(([k, n]) => (
              <div key={k} className="filter-chip" aria-checked={filter === k}
                onClick={() => setFilter(filter === k ? null : k)}
                style={{ background: filter === k ? 'var(--panel-2)' : undefined }}>
                <span className="swatch" style={{ background: clusterColor(k) }} />
                {k}
                <span className="count">{n}</span>
              </div>
            ))}
          </div>
          <div className="filter-group">
            <h3>Mastery</h3>
            {[
              { label: 'Strong', lc: '≥ 75%', w: 14, h: 14, color: 'var(--strong)' },
              { label: 'Stable', lc: '55–75%', w: 12, h: 12, color: 'var(--ok)' },
              { label: 'At-risk', lc: '40–55%', w: 10, h: 10, color: 'var(--risk)' },
              { label: 'Weak', lc: '< 40%', w: 8, h: 8, color: 'var(--weak)' },
              { label: 'Untouched', lc: '—', w: 8, h: 8, color: 'var(--untouched)', opacity: 0.6 },
            ].map(r => (
              <div key={r.label} className="legend-row">
                <span className="ls" style={{ width: r.w, height: r.h, background: r.color, opacity: r.opacity }} />
                {r.label}
                <span className="lc">{r.lc}</span>
              </div>
            ))}
          </div>
          <div className="filter-group">
            <h3>Reading</h3>
            <p style={{ fontSize: 12, color: 'var(--ink-3)', lineHeight: 1.5, margin: 0, fontStyle: 'italic', fontFamily: 'var(--f-display)' }}>
              Size and color show mastery. Lines are prerequisites.
            </p>
          </div>
        </aside>

        <div className="graph-stage">
          <div className="graph-overlay">
            <div className="eyebrow">Knowledge Graph · {CONCEPTS.length} concepts</div>
            <h1>The shape of <em>what you know</em></h1>
          </div>
          <GraphSvg
            nodes={graphNodes} edges={graphEdges}
            positions={positions} selected={selected} hovered={hovered}
            cascade={cascade} prereqs={prereqs} filter={filter}
            onSelect={setSelected}
            onHover={(id, x, y) => {
              if (id == null) { setHovered(null); setTip(null); return; }
              setHovered(id);
              setTip({ id, x: x!, y: y! });
            }}
          />
          {tip && (() => {
            const c = conceptById(tip.id);
            if (!c) return null;
            const m = c.mastery == null ? '—' : `${Math.round(c.mastery * 100)}%`;
            const next = c.nextReview <= 0 ? 'due now' : `in ${c.nextReview}d`;
            return (
              <div className="graph-tooltip show" style={{ left: tip.x, top: tip.y }}>
                <div className="tt-name">{c.name}</div>
                <div className="tt-meta">{m} mastery · review {next}</div>
              </div>
            );
          })()}
          <div className="graph-controls">
            <button aria-current={layout === 'force'} onClick={() => setLayout('force')}>Constellation</button>
            <button aria-current={layout === 'tree'} onClick={() => setLayout('tree')}>Hierarchy</button>
          </div>
        </div>

        <aside className="detail">
          {selected ? (
            <DetailPanel id={selected} onSelect={setSelected} onStudy={id => router.push(`/app/qna/${id}`)} />
          ) : (
            <div className="detail-empty">
              <div className="il" />
              <p>Hover any node to read it.<br />Click to inspect.</p>
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
