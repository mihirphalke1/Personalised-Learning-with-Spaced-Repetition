'use client';
import { useEffect, useMemo, useState, useRef, useCallback } from 'react';
import * as d3 from 'd3';
import GraphSvg, { GraphNode, GraphEdge, GraphSvgRef } from '@/components/GraphSvg';
import { masteryColor, masteryBucket } from '@/lib/memory';

const API = 'http://localhost:8000';

interface GNode { id: string; word: string; cluster: string; mastery: number | null; difficulty: number; stability: number; meaning?: string; phonetic?: string; }
interface GEdge { source: string; target: string; weight: number; relation: string; }

export default function GraphPage() {
  const [nodes, setNodes] = useState<GNode[]>([]);
  const [edges, setEdges] = useState<GEdge[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [masteryFilter, setMasteryFilter] = useState<string | null>(null);
  const [tip, setTip] = useState<{ id: string; x: number; y: number } | null>(null);
  const [positions, setPositions] = useState<Record<string, [number, number]>>({});

  const graphRef = useRef<GraphSvgRef>(null);
  const hoverTimeout = useRef<NodeJS.Timeout | null>(null);

  // Guided Mode State
  const [guidedMode, setGuidedMode] = useState(false);
  const [weakQueue, setWeakQueue] = useState<string[]>([]);
  const [guidedIndex, setGuidedIndex] = useState(0);
  const [showEmptyAlert, setShowEmptyAlert] = useState(false);

  useEffect(() => {
    fetch(`${API}/api/graph`)
      .then(r => r.json())
      .then(d => { setNodes(d.nodes || []); setEdges(d.edges || []); })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (nodes.length === 0) return;
    const simNodes = nodes.map(n => ({ ...n, id: n.id })) as (GNode & d3.SimulationNodeDatum)[];
    const simEdges = edges.map(e => ({ source: e.source, target: e.target, weight: e.weight }));

    // Non-clustered, organic layout
    const sim = d3.forceSimulation(simNodes)
      .force('link', d3.forceLink(simEdges).id((d: any) => d.id).distance(120).strength(0.05))
      .force('charge', d3.forceManyBody().strength(-300).distanceMax(600))
      .force('center', d3.forceCenter(500, 350).strength(0.05))
      .force('collide', d3.forceCollide().radius(40).strength(0.8))
      .stop();

    sim.tick(300);

    const pos: Record<string, [number, number]> = {};
    simNodes.forEach(n => {
      pos[n.id] = [n.x ?? 0, n.y ?? 0];
    });
    setPositions(pos);
  }, [nodes, edges]);

  // In guided mode, show ALL nodes (not just weak) so synonyms are visible
  const graphNodes = useMemo<GraphNode[]>(() => {
    return nodes.map(n => ({ id: n.id, name: n.word, mastery: n.mastery, cluster: n.cluster, meaning: n.meaning, phonetic: n.phonetic }));
  }, [nodes]);

  const graphEdges = useMemo<GraphEdge[]>(() => {
    return edges.map(e => ({ source: e.source, target: e.target, isPrereq: e.relation === 'synonym' }));
  }, [edges]);

  // Compute synonym set for the currently focused node in guided mode
  const guidedSynonyms = useMemo(() => {
    if (!guidedMode || !selected) return new Set<string>();
    const syns = new Set<string>();
    edges.forEach(e => {
      if (e.source === selected) syns.add(e.target);
      if (e.target === selected) syns.add(e.source);
    });
    return syns;
  }, [guidedMode, selected, edges]);

  // Use hovered node for cascade/prereqs if no node is explicitly selected, to highlight edges instantly on hover
  const activeFocus = selected || hovered;

  const cascade = useMemo(() => {
    const set = new Set<string>();
    if (!activeFocus) return set;
    edges.filter(e => e.source === activeFocus).forEach(e => set.add(e.target));
    return set;
  }, [activeFocus, edges]);

  const prereqs = useMemo(() => {
    const set = new Set<string>();
    if (!activeFocus) return set;
    edges.filter(e => e.target === activeFocus).forEach(e => set.add(e.source));
    return set;
  }, [activeFocus, edges]);

  const handleSelect = useCallback((id: string | null) => {
    setSelected(id);
    if (id && graphRef.current && positions[id]) {
      const p = positions[id];

      if (guidedMode) {
        // Collect all neighbor positions for bounds-aware camera
        const clusterPoints: [number, number][] = [p];
        edges.forEach(e => {
          const neighborId = e.source === id ? e.target : e.target === id ? e.source : null;
          if (neighborId && positions[neighborId]) {
            clusterPoints.push(positions[neighborId]);
          }
        });
        graphRef.current.zoomToCluster(clusterPoints, p[0], p[1]);
      } else {
        graphRef.current.zoomToNode(p[0], p[1], 1.6);
      }
    }
  }, [positions, guidedMode, edges]);

  // Handle window resize to re-center graph
  useEffect(() => {
    let timeoutId: NodeJS.Timeout;
    const handleResize = () => {
      clearTimeout(timeoutId);
      timeoutId = setTimeout(() => {
        if (selected) {
          handleSelect(selected);
        }
      }, 300); // debounce
    };

    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      clearTimeout(timeoutId);
    };
  }, [selected, handleSelect]);

  const startGuidedMode = () => {
    const sorted = nodes
      .filter(n => masteryBucket(n.mastery) === 'weak')
      .sort((a, b) => {
        const ma = a.mastery ?? -1;
        const mb = b.mastery ?? -1;
        return ma - mb;
      })
      .map(n => n.id);
    
    if (sorted.length === 0) {
      setShowEmptyAlert(true);
      return;
    }
    
    setShowEmptyAlert(false);
    setWeakQueue(sorted);
    setGuidedIndex(0);
    setGuidedMode(true);
    handleSelect(sorted[0]);
  };

  const prevGuidedWord = () => {
    if (guidedIndex - 1 >= 0) {
      const prevId = weakQueue[guidedIndex - 1];
      setGuidedIndex(i => i - 1);
      handleSelect(prevId);
    }
  };

  const nextGuidedWord = () => {
    if (guidedIndex + 1 < weakQueue.length) {
      const nextId = weakQueue[guidedIndex + 1];
      setGuidedIndex(i => i + 1);
      handleSelect(nextId);
    }
  };

  const exitGuidedMode = () => {
    setGuidedMode(false);
    setWeakQueue([]);
    setGuidedIndex(0);
    setSelected(null);
  };

  const selectedNode = selected ? nodes.find(n => n.id === selected) : null;

  return (
    <main className="main full page-fade" style={{ maxWidth: 'none', padding: 0 }}>
      <div className="graph-shell">
        <aside className="graph-side" style={{ display: 'flex', flexDirection: 'column' }}>
          
          <div className="filter-group" style={{ marginBottom: 24 }}>
            <div style={{ display: 'flex', background: 'var(--panel-2)', padding: 4, borderRadius: 8 }}>
              <button 
                onClick={() => { exitGuidedMode(); setShowEmptyAlert(false); }}
                style={{ flex: 1, padding: '8px 0', background: guidedMode ? 'transparent' : 'var(--bg)', color: guidedMode ? 'var(--ink-3)' : 'var(--ink)', border: 'none', borderRadius: 6, cursor: 'pointer', fontWeight: 500, fontSize: 13, boxShadow: guidedMode ? 'none' : '0 1px 3px rgba(0,0,0,0.1)' }}>
                Explore Mode
              </button>
              <button 
                onClick={startGuidedMode}
                style={{ flex: 1, padding: '8px 0', background: guidedMode ? 'var(--bg)' : 'transparent', color: guidedMode ? 'var(--ink)' : 'var(--ink-3)', border: 'none', borderRadius: 6, cursor: 'pointer', fontWeight: 500, fontSize: 13, boxShadow: guidedMode ? '0 1px 3px rgba(0,0,0,0.1)' : 'none' }}>
                Guided Learning
              </button>
            </div>
          </div>

          <div className="filter-group" style={{ opacity: guidedMode ? 0.3 : 1, pointerEvents: guidedMode ? 'none' : 'auto' }}>
            <h3>Mastery Filter</h3>
            {[
              { label: 'Strong', color: 'var(--strong)' },
              { label: 'Stable', color: 'var(--ok)' },
              { label: 'At-risk', color: 'var(--risk)' },
              { label: 'Weak', color: 'var(--weak)' },
              { label: 'Untouched', color: 'var(--untouched)' },
            ].map(r => {
              const isActive = masteryFilter === r.label;
              return (
                <div key={r.label} className="filter-chip" aria-checked={isActive}
                  onClick={() => setMasteryFilter(isActive ? null : r.label)}
                  style={{ background: isActive ? 'var(--panel-2)' : undefined }}>
                  <span className="swatch" style={{ background: r.color }} />
                  {r.label}
                  <span className="count">
                    {nodes.filter(n => {
                      const b = masteryBucket(n.mastery);
                      if (r.label === 'Strong') return b === 'strong';
                      if (r.label === 'Stable') return b === 'ok';
                      if (r.label === 'At-risk') return b === 'risk';
                      if (r.label === 'Weak') return b === 'weak';
                      if (r.label === 'Untouched') return b === 'untouched';
                      return false;
                    }).length}
                  </span>
                </div>
              );
            })}
          </div>

          <div style={{ marginTop: 'auto', paddingTop: 20 }}>
            {guidedMode && (
              <div style={{ background: 'var(--panel-2)', padding: 16, borderRadius: 8, border: '1px solid var(--weak)' }}>
                <h4 style={{ margin: '0 0 8px', fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.1em', color: 'var(--weak)' }}>Guided Flow Active</h4>
                <p style={{ margin: '0 0 16px', fontSize: 13, color: 'var(--ink-2)' }}>
                  Reviewing Word {guidedIndex + 1} of {weakQueue.length}
                </p>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button onClick={prevGuidedWord} disabled={guidedIndex === 0} style={{ flex: 1, padding: '8px 0', background: 'transparent', border: '1px solid var(--rule)', borderRadius: 6, cursor: guidedIndex === 0 ? 'not-allowed' : 'pointer', color: guidedIndex === 0 ? 'var(--ink-4)' : 'var(--ink-2)' }}>← Prev</button>
                  <button onClick={nextGuidedWord} disabled={guidedIndex + 1 === weakQueue.length} style={{ flex: 1, padding: '8px 0', background: 'var(--weak)', color: 'white', border: 'none', borderRadius: 6, cursor: guidedIndex + 1 === weakQueue.length ? 'not-allowed' : 'pointer', fontWeight: 500 }}>
                    Next →
                  </button>
                </div>
              </div>
            )}
            {showEmptyAlert && !guidedMode && (
              <div style={{ background: 'var(--panel-2)', padding: 16, borderRadius: 8, border: '1px solid var(--rule)' }}>
                <h4 style={{ margin: '0 0 8px', fontSize: 12, fontWeight: 600, color: 'var(--ink)' }}>All Caught Up!</h4>
                <p style={{ margin: 0, fontSize: 13, color: 'var(--ink-2)', lineHeight: 1.5 }}>
                  You don't have any words classified as <strong>Weak</strong> right now. Keep reviewing to let the spaced-repetition engine measure your memory decay!
                </p>
              </div>
            )}
          </div>
        </aside>

        <div className="graph-stage" style={{ position: 'relative' }}>
          <div className="graph-overlay">
            <div className="eyebrow">Knowledge Space · {nodes.length} words</div>
            <h1>The shape of <em>what you know</em></h1>
          </div>
          
          <div style={{ position: 'absolute', inset: 0 }}>
            <GraphSvg
              ref={graphRef}
              nodes={graphNodes} edges={graphEdges}
              positions={positions} selected={selected} hovered={hovered}
              cascade={cascade} prereqs={prereqs} 
              filter={null} masteryFilter={masteryFilter} guidedMode={guidedMode}
              guidedSynonyms={guidedSynonyms}
              onSelect={handleSelect}
              onHover={(id, x, y) => {
                if (hoverTimeout.current) clearTimeout(hoverTimeout.current);
                if (id == null) {
                  hoverTimeout.current = setTimeout(() => {
                    setHovered(null);
                    setTip(null);
                  }, 250);
                  return;
                }
                
                let adjustedX = x!;
                let adjustedY = y!;
                let flip = false;

                if (typeof window !== 'undefined') {
                  const padding = 20;
                  const halfWidth = 140; 
                  const vw = window.innerWidth;
                  
                  // Horizontal bounds
                  if (adjustedX + halfWidth + padding > vw) {
                    adjustedX = vw - halfWidth - padding;
                  }
                  if (adjustedX - halfWidth - padding < 0) {
                    adjustedX = halfWidth + padding;
                  }

                  // Vertical bounds (if near top, flip to bottom)
                  if (adjustedY < 180) {
                    flip = true;
                  }
                }
                
                setHovered(id);
                setTip({ id, x: adjustedX, y: adjustedY, flip } as any);
              }}
            />
          </div>

          {tip && (() => {
            const n = nodes.find(x => x.id === tip.id);
            if (!n) return null;
            const isFlipped = (tip as any).flip;
            return (
              <div 
                className="graph-tooltip show" 
                style={{ 
                  left: tip.x, 
                  top: tip.y, 
                  transform: isFlipped ? 'translate(-50%, 20px)' : 'translate(-50%, calc(-100% - 20px))',
                  pointerEvents: 'auto', 
                  padding: '12px 16px', 
                  maxWidth: 280, 
                  boxShadow: '0 12px 40px rgba(0,0,0,0.15)',
                  border: '1px solid var(--rule)',
                  background: 'var(--bg)',
                  wordWrap: 'break-word',
                  whiteSpace: 'normal'
                }}
                onMouseEnter={() => {
                  if (hoverTimeout.current) clearTimeout(hoverTimeout.current);
                }}
                onMouseLeave={() => {
                  setHovered(null); setTip(null);
                }}
              >
                {/* Arrow indicator */}
                <div style={{
                  position: 'absolute',
                  left: '50%',
                  transform: 'translateX(-50%) rotate(45deg)',
                  width: 10,
                  height: 10,
                  background: 'var(--bg)',
                  borderLeft: isFlipped ? '1px solid var(--rule)' : 'none',
                  borderTop: isFlipped ? '1px solid var(--rule)' : 'none',
                  borderRight: isFlipped ? 'none' : '1px solid var(--rule)',
                  borderBottom: isFlipped ? 'none' : '1px solid var(--rule)',
                  [isFlipped ? 'top' : 'bottom']: -5,
                  zIndex: -1
                }} />
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                  <div className="tt-name" style={{ fontSize: 15, fontWeight: 600, color: 'var(--ink)' }}>{n.word}</div>
                  {n.phonetic && <div style={{ fontSize: 13, color: 'var(--ink-3)' }}>{n.phonetic}</div>}
                  <button onClick={() => {
                    if (window.speechSynthesis) {
                      const u = new SpeechSynthesisUtterance(n.word);
                      window.speechSynthesis.speak(u);
                    }
                  }} style={{ background: 'var(--panel-2)', border: 'none', borderRadius: '50%', cursor: 'pointer', width: 24, height: 24, color: 'var(--ink-2)', display: 'flex', alignItems: 'center', justifyContent: 'center', marginLeft: 'auto' }} title="Listen">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon><path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path><path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path></svg>
                  </button>
                </div>
                {n.meaning && (
                  <div style={{ 
                    fontSize: 13, 
                    color: 'var(--ink-2)', 
                    lineHeight: 1.4,
                    display: '-webkit-box',
                    WebkitLineClamp: 4,
                    WebkitBoxOrient: 'vertical',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis'
                  }}>
                    {n.meaning}
                  </div>
                )}
              </div>
            );
          })()}
        </div>

        <aside className="detail">
          {selectedNode ? (
            <div>
              <div className="d-eyebrow">{selectedNode.cluster}</div>
              <h2>{selectedNode.word}</h2>
              <div className="d-mastery">
                <div className="row">
                  <span className="l">Mastery</span>
                  <span className="v" style={{ color: masteryColor(selectedNode.mastery) }}>
                    {selectedNode.mastery != null ? `${Math.round(selectedNode.mastery * 100)}%` : '—'}
                  </span>
                </div>
                <div className="d-bar">
                  <i style={{ width: `${(selectedNode.mastery || 0) * 100}%`, background: masteryColor(selectedNode.mastery) }} />
                </div>
              </div>
              <div className="d-stats">
                <div className="cell"><div className="l">Stability</div><div className="v">{selectedNode.stability.toFixed(1)}<small>days</small></div></div>
                <div className="cell"><div className="l">Difficulty</div><div className="v">{Math.round(selectedNode.difficulty * 100)}<small>/100</small></div></div>
              </div>
              <div className="d-section">
                <div className="sl">Connected Words</div>
                <div className="d-prereq">
                  {edges
                    .filter(e => e.source === selectedNode.id || e.target === selectedNode.id)
                    .map(e => {
                      const otherId = e.source === selectedNode.id ? e.target : e.source;
                      const other = nodes.find(n => n.id === otherId);
                      return (
                        <span key={otherId} className="chip" onClick={() => handleSelect(otherId)}>
                          <span className="dot" style={{ background: masteryColor(other?.mastery ?? null) }} />
                          {other?.word || otherId}
                        </span>
                      );
                    })}
                </div>
              </div>
            </div>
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
