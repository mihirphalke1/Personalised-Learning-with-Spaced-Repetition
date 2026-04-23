'use client';
import { useRef, useCallback, useEffect, forwardRef, useImperativeHandle } from 'react';
import * as d3 from 'd3';
import { masteryColor, masteryBucket } from '@/lib/memory';

export interface GraphNode {
  id: string;
  name: string;
  mastery: number | null;
  cluster: string;
  meaning?: string | null;
  phonetic?: string | null;
}

export interface GraphEdge {
  source: string;
  target: string;
  isPrereq?: boolean;
}

export interface GraphSvgRef {
  zoomToNode: (x: number, y: number, scale?: number) => void;
}

const VB_W = 1000, VB_H = 700;

const GraphSvg = forwardRef<GraphSvgRef, { 
  nodes: GraphNode[];
  edges: GraphEdge[];
  positions: Record<string, [number, number]>;
  selected: string | null;
  hovered: string | null;
  cascade: Set<string>;
  prereqs: Set<string>;
  filter: string | null;
  masteryFilter?: string | null;
  guidedMode?: boolean;
  onSelect: (id: string) => void;
  onHover: (id: string | null, x?: number, y?: number) => void;
}>(({ 
  nodes, 
  edges, 
  positions, 
  selected, 
  hovered, 
  cascade, 
  prereqs, 
  filter, 
  masteryFilter,
  guidedMode,
  onSelect, 
  onHover 
}, ref) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);

  // Expose imperative handle for auto-centering
  useImperativeHandle(ref, () => ({
    zoomToNode: (x: number, y: number, scale: number = 1.8) => {
      if (!svgRef.current) return;
      const svg = d3.select(svgRef.current);
      // We calculate the transform so that (x,y) becomes the center of (VB_W, VB_H)
      const transform = d3.zoomIdentity
        .translate(VB_W / 2, VB_H / 2)
        .scale(scale)
        .translate(-x, -y);

      svg.transition()
        .duration(700)
        .ease(d3.easeCubicInOut)
        .call(zoomBehaviorRef.current!.transform as any, transform);
    }
  }));

  const zoomBehaviorRef = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);

  useEffect(() => {
    if (!svgRef.current || !gRef.current) return;
    const svg = d3.select(svgRef.current);
    const g = d3.select(gRef.current);

    const zoom = d3.zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.3, 4])
      .on('zoom', (e) => {
        g.attr('transform', e.transform);
      });
    
    zoomBehaviorRef.current = zoom;
    svg.call(zoom);

    // Initial transform to fit the graph nicely?
    // svg.call(zoom.transform as any, d3.zoomIdentity);
  }, []);

  const isDim = useCallback((id: string) => {
    const c = nodes.find(x => x.id === id);
    if (!c) return false;
    
    if (filter && c.cluster !== filter) return true;
    
    if (masteryFilter) {
      const b = masteryBucket(c.mastery);
      if (masteryFilter === 'Strong' && b !== 'strong') return true;
      if (masteryFilter === 'Stable' && b !== 'ok') return true;
      if (masteryFilter === 'At-risk' && b !== 'risk') return true;
      if (masteryFilter === 'Weak' && b !== 'weak') return true;
      if (masteryFilter === 'Untouched' && b !== 'untouched') return true;
    }

    return false;
  }, [filter, masteryFilter, nodes]);

  const toClient = (x: number, y: number) => {
    const svg = svgRef.current;
    const g = gRef.current;
    if (!svg || !g) return { x: 0, y: 0 };
    
    // Get the current d3 transform
    const transform = d3.zoomTransform(svg);
    const tx = x * transform.k + transform.x;
    const ty = y * transform.k + transform.y;

    const rect = svg.getBoundingClientRect();
    const stageRect = svg.parentElement!.getBoundingClientRect();
    return {
      x: (tx / VB_W) * rect.width + (rect.left - stageRect.left),
      y: (ty / VB_H) * rect.height + (rect.top - stageRect.top),
    };
  };

  return (
    <svg ref={svgRef} viewBox={`0 0 ${VB_W} ${VB_H}`} preserveAspectRatio="xMidYMid meet" style={{ cursor: 'grab' }} onMouseDown={(e) => { e.currentTarget.style.cursor = 'grabbing'; }} onMouseUp={(e) => { e.currentTarget.style.cursor = 'grab'; }} onMouseLeave={(e) => { e.currentTarget.style.cursor = 'grab'; }}>
      <defs>
        <radialGradient id="halo" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.25" />
          <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="halo-weak" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="var(--weak)" stopOpacity="0.25" />
          <stop offset="100%" stopColor="var(--weak)" stopOpacity="0" />
        </radialGradient>
      </defs>

      <g ref={gRef}>
        {Array.from({ length: 12 }).map((_, r) =>
          Array.from({ length: 16 }).map((_, c) => (
            <circle key={`${r}-${c}`} cx={-100 + c * 80} cy={-100 + r * 80} r="0.6"
              fill="var(--ink-4)" opacity="0.18" />
          ))
        )}

        <g>
          {edges.map((edge, i) => {
            const a = edge.source, b = edge.target;
            const pa = positions[a], pb = positions[b];
            if (!pa || !pb) return null;
            const involves = selected === a || selected === b;
            const isPrereqEdge = selected === b && edge.isPrereq;
            const inCascade = selected === a && cascade.has(b);
            const dim = (filter || masteryFilter) && (isDim(a) || isDim(b));
            let stroke = 'var(--ink-4)';
            let opacity = 0.30;
            let width = 1;
            if (involves || inCascade || isPrereqEdge) {
              stroke = 'var(--accent)';
              opacity = isPrereqEdge ? 0.85 : 0.55;
              width = 1.5;
            }
            if (dim && !involves && !inCascade && !isPrereqEdge) opacity = 0.05;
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
          <circle cx={positions[selected][0]} cy={positions[selected][1]} r="70"
            fill={guidedMode ? "url(#halo-weak)" : "url(#halo)"} style={{ pointerEvents: 'none' }} />
        )}

        <g>
          {nodes.map(c => {
            const p = positions[c.id]; if (!p) return null;
            const m = c.mastery;
            const baseR = m == null ? 6 : 6 + m * 12;
            const r = guidedMode && selected === c.id ? baseR * 1.3 : baseR;
            const fill = masteryColor(m);
            const isSel = selected === c.id;
            const isHov = hovered === c.id;
            const inCas = cascade.has(c.id);
            const isPre = prereqs.has(c.id);
            const dim = isDim(c.id);
            const opacity = dim ? 0.15 : (selected && !isSel && !inCas && !isPre ? 0.35 : 1);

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
                  <circle cx={p[0]} cy={p[1]} r={r + (guidedMode ? 8 : 5)}
                    fill="none" stroke={guidedMode ? 'var(--weak)' : 'var(--accent)'} strokeWidth="2" opacity="0.8" />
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
                  fontSize={isSel ? 14 : 11}
                  fontWeight={isSel ? 600 : 400}
                  fontFamily="var(--f-display)"
                  fill={isSel ? 'var(--ink)' : 'var(--ink-2)'}
                  fontStyle={m == null ? 'italic' : 'normal'}
                  style={{ pointerEvents: 'none' }}
                >
                  {c.name}
                </text>
              </g>
            );
          })}
        </g>
      </g>
    </svg>
  );
});

GraphSvg.displayName = 'GraphSvg';
export default GraphSvg;
