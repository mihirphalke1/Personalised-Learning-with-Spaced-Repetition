'use client';
import { useState, useMemo } from 'react';
import { useRouter } from 'next/navigation';
import { EXTRACTED, type ExtractedConcept } from '@/data/extracted';
import { CLUSTER_COLORS } from '@/lib/graph';

type ConceptState = ExtractedConcept['state'];

export default function ConceptsPage() {
  const router = useRouter();
  const [items, setItems] = useState<ExtractedConcept[]>(EXTRACTED);

  const clusters = useMemo(() => {
    const order = ['Foundations', 'Supervised', 'Unsupervised', 'Neural Networks', 'Evaluation'];
    const grouped: Record<string, ExtractedConcept[]> = {};
    for (const it of items) { (grouped[it.cluster] = grouped[it.cluster] || []).push(it); }
    return order.filter(c => grouped[c]).map(c => ({ name: c, items: grouped[c] }));
  }, [items]);

  const setState = (id: string, state: ConceptState) =>
    setItems(prev => prev.map(it => it.id === id ? { ...it, state } : it));
  const acceptAll = () => setItems(prev => prev.map(it => it.state === 'pending' ? { ...it, state: 'accepted' } : it));
  const resetAll = () => setItems(EXTRACTED);

  const accepted = items.filter(it => it.state === 'accepted').length;
  const merged = items.filter(it => it.state === 'merged').length;
  const rejected = items.filter(it => it.state === 'rejected').length;
  const pending = items.filter(it => it.state === 'pending').length;

  return (
    <main className="main page-fade">
      <header className="page-head">
        <div>
          <div className="eyebrow">MODULE 05 — EXTRACTED CONCEPTS</div>
          <h1 className="page-title">Review what we <em>found.</em></h1>
        </div>
      </header>

      <div className="cx-head">
        <div>
          <div className="eyebrow" style={{ marginBottom: 6 }}>Status</div>
          <div style={{ fontFamily: 'var(--f-mono)', fontSize: 12, color: 'var(--ink-2)', letterSpacing: '0.04em' }}>
            <span style={{ color: 'var(--strong)' }}>●</span> {accepted} accepted &nbsp;·&nbsp;
            <span style={{ color: 'var(--accent-2)' }}>●</span> {merged} merged &nbsp;·&nbsp;
            <span style={{ color: 'var(--ink-4)' }}>●</span> {rejected} rejected &nbsp;·&nbsp;
            <span style={{ color: 'var(--ink-3)' }}>○</span> {pending} pending
          </div>
        </div>
        <div className="cx-bulk">
          <button onClick={acceptAll}>Accept all pending</button>
          <button onClick={resetAll}>Reset</button>
        </div>
      </div>

      {clusters.map(cl => (
        <section key={cl.name} className="cx-cluster">
          <h3>
            <span className="swatch" style={{ background: CLUSTER_COLORS[cl.name] || 'var(--ink-3)' }} />
            {cl.name}
            <em>{cl.items.length} concepts</em>
          </h3>
          <div className="hint">
            {cl.items.some(i => i.duplicateOf)
              ? '// heads up — we flagged a possible duplicate in this cluster.'
              : '// click a card to accept; use the actions to merge or reject.'}
          </div>
          <div className="cx-grid">
            {cl.items.map(c => (
              <div key={c.id} className="cx-card" data-state={c.state}
                onClick={() => { if (c.state === 'pending') setState(c.id, 'accepted'); }}>
                <div className="state-flag">
                  {c.state === 'accepted' && '✓ IN GRAPH'}
                  {c.state === 'merged' && '⇢ MERGED'}
                  {c.state === 'rejected' && 'REJECTED'}
                  {c.state === 'pending' && (c.duplicateOf ? 'POSSIBLE DUPLICATE' : 'PENDING')}
                </div>
                <div className="cname">{c.name}</div>
                <div className="src">{c.source}</div>
                <div className="snip">&ldquo;{c.snip}&rdquo;</div>
                <div className="actions" onClick={e => e.stopPropagation()}>
                  <button data-act="accept" className={c.state === 'accepted' ? 'on' : ''}
                    onClick={() => setState(c.id, 'accepted')}>Accept</button>
                  <button data-act="merge" className={c.state === 'merged' ? 'on' : ''}
                    onClick={() => setState(c.id, 'merged')}
                    title={c.duplicateOf ? 'Merge with ' + c.duplicateOf : ''}>Merge</button>
                  <button data-act="reject" className={c.state === 'rejected' ? 'on' : ''}
                    onClick={() => setState(c.id, 'rejected')}>Reject</button>
                </div>
              </div>
            ))}
          </div>
        </section>
      ))}

      <div className="cx-commit">
        <div>
          <div className="body">Commit <em>{accepted + merged} concepts</em> to your knowledge graph.</div>
          <div className="nums">{rejected} REJECTED · {pending} STILL PENDING</div>
        </div>
        <button className="go" onClick={() => router.push('/app/graph')}>Commit & open graph →</button>
      </div>
    </main>
  );
}
