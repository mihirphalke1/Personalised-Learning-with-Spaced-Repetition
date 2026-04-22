'use client';
import { useState, useRef, useMemo, useCallback } from 'react';
import { useRouter } from 'next/navigation';
import { CONCEPTS } from '@/data/concepts';
import { EDGES_TUPLE } from '@/data/edges';
import { masteryColor, masteryBucket } from '@/lib/memory';
import { conceptById, prereqsOf, dependentsOf, cascadeFrom, clusterColor, forceLayout, treeLayout } from '@/lib/graph';

const VB_W = 1000, VB_H = 700;

function GraphSvg({ positions, selected, hovered, cascade, prereqs, filter, onSelect, onHover }: {
  positions: Record<string, [number, number]>;
  selected: string | null;
  hovered: string | null;
  cascade: Set<string>;
  prereqs: Set<string>;
  filter: string | null;
  onSelect: (id: string) => void;
  onHover: (id: string | null, x?: number, y?: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);

  const isDim = useCallback((id: string) => {
    if (!filter) return false;
    const c = CONCEPTS.find(x => x.id === id);
    return c?.cluster !== filter;
  }, [filter]);

  const toClient = (x: number, y: number) => {
    const svg = svgRef.current;
    if (!svg) return { x: 0, y: 0 };
    const rect = svg.getBoundingClientRect();
    const stageRect = svg.parentElement!.getBoundingClientRect();
    return {
      x: (x / VB_W) * rect.width + (rect.left - stageRect.left),
      y: (y / VB_H) * rect.height + (rect.top - stageRect.top),
    };
  };

  return (
    <svg ref={svgRef} viewBox={`0 0 ${VB_W} ${VB_H}`} preserveAspectRatio="xMidYMid meet">
      <defs>
        <radialGradient id="halo" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.15" />
          <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
        </radialGradient>
      </defs>

      {Array.from({ length: 8 }).map((_, r) =>
        Array.from({ length: 12 }).map((_, c) => (
          <circle key={`${r}-${c}`} cx={50 + c * 80} cy={60 + r * 80} r="0.6"
            fill="var(--ink-4)" opacity="0.18" />
        ))
      )}

      <g>
        {EDGES_TUPLE.map(([a, b], i) => {
          const pa = positions[a], pb = positions[b];
          if (!pa || !pb) return null;
          const involves = selected === a || selected === b;
          const isPrereqEdge = selected === b && prereqs.has(a);
          const inCascade = selected === a && cascade.has(b);
          const dim = filter && (isDim(a) || isDim(b));
          let stroke = 'var(--ink-4)';
          let opacity = 0.30;
          let width = 1;
          if (involves || inCascade || isPrereqEdge) {
            stroke = 'var(--accent)';
            opacity = isPrereqEdge ? 0.85 : 0.55;
            width = 1.5;
          }
          if (dim) opacity = 0.08;
          const mx = (pa[0] + pb[0]) / 2;
          const my = (pa[1] + pb[1]) / 2;
          const dx = pb[0] - pa[0], dy = pb[1] - pa[1];
          const len = Math.sqrt(dx * dx + dy * dy) || 1;
          const off = Math.min(20, len * 0.06);
          const cx = mx + (-dy / len) * off;
          const cy = my + (dx / len) * off;
          return (
            <path key={i}
              d={`M${pa[0]} ${pa[1]} Q${cx} ${cy} ${pb[0]} ${pb[1]}`}
              stroke={stroke} strokeWidth={width} fill="none" opacity={opacity} />
          );
        })}
      </g>

      {selected && positions[selected] && (
        <circle cx={positions[selected][0]} cy={positions[selected][1]} r="60"
          fill="url(#halo)" />
      )}

      <g>
        {CONCEPTS.map(c => {
          const p = positions[c.id]; if (!p) return null;
          const m = c.mastery;
          const r = m == null ? 6 : 6 + m * 12;
          const fill = masteryColor(m);
          const isSel = selected === c.id;
          const isHov = hovered === c.id;
          const inCas = cascade.has(c.id);
          const isPre = prereqs.has(c.id);
          const dim = isDim(c.id);
          const opacity = dim ? 0.20 : (selected && !isSel && !inCas && !isPre ? 0.55 : 1);

          return (
            <g key={c.id}
              style={{ cursor: 'pointer', transition: 'opacity 200ms' }}
              opacity={opacity}
              onMouseEnter={() => {
                const { x, y } = toClient(p[0], p[1]);
                onHover(c.id, x, y);
              }}
              onMouseLeave={() => onHover(null)}
              onClick={() => onSelect(c.id)}
            >
              {isSel && (
                <circle cx={p[0]} cy={p[1]} r={r + 5}
                  fill="none" stroke="var(--accent)" strokeWidth="1.5" opacity="0.7" />
              )}
              {isHov && !isSel && (
                <circle cx={p[0]} cy={p[1]} r={r + 4}
                  fill="none" stroke="var(--ink-3)" strokeWidth="1" opacity="0.5" />
              )}
              <circle cx={p[0]} cy={p[1]} r={r}
                fill={fill} stroke="var(--bg)" strokeWidth="1.5"
                style={{ transition: 'r 300ms, fill 300ms' }} />
              {m == null && (
                <circle cx={p[0]} cy={p[1]} r={r}
                  fill="none" stroke="var(--ink-3)" strokeWidth="1"
                  strokeDasharray="2 2" opacity="0.6" />
              )}
              <text x={p[0]} y={p[1] + r + 14}
                textAnchor="middle"
                fontSize={isSel ? 13 : 11}
                fontFamily="var(--f-display)"
                fill={isSel ? 'var(--ink)' : 'var(--ink-2)'}
                fontStyle={m == null ? 'italic' : 'normal'}
              >
                {c.name}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}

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
