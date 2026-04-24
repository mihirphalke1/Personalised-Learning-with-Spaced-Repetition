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
  zoomToCluster: (points: [number, number][], focusX: number, focusY: number) => void;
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
  guidedSynonyms?: Set<string>;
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
  guidedSynonyms,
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
      const transform = d3.zoomIdentity
        .translate(VB_W / 2, VB_H / 2)
        .scale(scale)
        .translate(-x, -y);

      svg.transition()
        .duration(650)
        .ease(d3.easeCubicInOut)
        .call(zoomBehaviorRef.current!.transform as any, transform);
    },

    zoomToCluster: (points: [number, number][], focusX: number, focusY: number) => {
      if (!svgRef.current || points.length === 0) return;
      const svg = d3.select(svgRef.current);

      // Compute bounding box of all points
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const [px, py] of points) {
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
      }

      // Add 25% padding to account for long label texts and node radii
      const padX = Math.max((maxX - minX) * 0.25, 80);
      const padY = Math.max((maxY - minY) * 0.25, 80);
      minX -= padX; maxX += padX;
      minY -= padY; maxY += padY;

      const bboxW = maxX - minX;
      const bboxH = maxY - minY;
      const centerX = (minX + maxX) / 2;
      const centerY = (minY + maxY) / 2;

      // Calculate scale to fit bbox in viewbox
      const scaleX = VB_W / bboxW;
      const scaleY = VB_H / bboxH;
      let scale = Math.min(scaleX, scaleY);

      // Clamp scale: don't zoom in too far (max 2.2) or too far out (min 0.5)
      scale = Math.max(0.5, Math.min(scale, 2.2));

      // If cluster is very spread out (scale < 0.8), prioritize centering on focus node
      const finalCenterX = scale < 0.8 ? focusX : centerX;
      const finalCenterY = scale < 0.8 ? focusY : centerY;
      const finalScale = scale < 0.8 ? 1.2 : scale;

      const transform = d3.zoomIdentity
        .translate(VB_W / 2, VB_H / 2)
        .scale(finalScale)
        .translate(-finalCenterX, -finalCenterY);

      svg.transition()
        .duration(650)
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

            // Guided mode: highlight synonym edges
            const isSynonymEdge = guidedMode && guidedSynonyms && selected && (
              (a === selected && guidedSynonyms.has(b)) ||
              (b === selected && guidedSynonyms.has(a))
            );
            const isBetweenSynonyms = guidedMode && guidedSynonyms &&
              guidedSynonyms.has(a) && guidedSynonyms.has(b);

            let stroke = 'var(--ink-4)';
            let opacity = 0.30;
            let width = 1;

            if (guidedMode && selected) {
              // In guided mode with a focused word
              if (isSynonymEdge) {
                stroke = 'var(--accent)';
                opacity = 0.85;
                width = 2;
              } else if (isBetweenSynonyms) {
                stroke = 'var(--accent)';
                opacity = 0.45;
                width = 1.5;
              } else {
                opacity = 0.04;
              }
            } else {
              // Normal mode
              if (involves || inCascade || isPrereqEdge) {
                stroke = 'var(--accent)';
                opacity = isPrereqEdge ? 0.85 : 0.55;
                width = 1.5;
              }
              if (dim && !involves && !inCascade && !isPrereqEdge) opacity = 0.05;
            }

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
                stroke={stroke} strokeWidth={width} fill="none" opacity={opacity}
                style={{ transition: 'opacity 400ms, stroke-width 300ms' }} />
            );
          })}
        </g>

        {selected && positions[selected] && (
          <circle cx={positions[selected][0]} cy={positions[selected][1]} r="70"
            fill={guidedMode ? "url(#halo-weak)" : "url(#halo)"} style={{ pointerEvents: 'none' }} />
        )}

        {/* Synonym halos in guided mode */}
        {guidedMode && guidedSynonyms && Array.from(guidedSynonyms).map(synId => {
          const sp = positions[synId];
          if (!sp) return null;
          return (
            <circle key={`syn-halo-${synId}`} cx={sp[0]} cy={sp[1]} r="40"
              fill="url(#halo)" style={{ pointerEvents: 'none', transition: 'opacity 400ms' }} opacity={0.6} />
          );
        })}

        <g>
          {nodes.map(c => {
            const p = positions[c.id]; if (!p) return null;
            const m = c.mastery;
            const baseR = m == null ? 6 : 6 + m * 12;

            // Guided mode: tiered sizing
            const isFocused = guidedMode && selected === c.id;
            const isGuidedSynonym = guidedMode && guidedSynonyms && guidedSynonyms.has(c.id);
            const r = isFocused ? baseR * 1.5
                    : isGuidedSynonym ? baseR * 1.2
                    : guidedMode && selected === c.id ? baseR * 1.3
                    : baseR;

            const fill = masteryColor(m);
            const isSel = selected === c.id;
            const isHov = hovered === c.id;
            const inCas = cascade.has(c.id);
            const isPre = prereqs.has(c.id);
            const dim = isDim(c.id);

            // Guided mode: tiered opacity
            let opacity: number;
            if (guidedMode && selected) {
              if (isFocused) opacity = 1;
              else if (isGuidedSynonym) opacity = 0.9;
              else opacity = 0.10;
            } else {
              opacity = dim ? 0.15 : (selected && !isSel && !inCas && !isPre ? 0.35 : 1);
            }

            // Label sizing in guided mode
            const labelSize = isFocused ? 15 : isGuidedSynonym ? 12.5 : isSel ? 14 : 11;
            const labelWeight = isFocused ? 700 : isGuidedSynonym ? 500 : isSel ? 600 : 400;

            return (
              <g key={c.id}
                style={{ cursor: 'pointer', transition: 'opacity 400ms' }}
                opacity={opacity}
                onMouseEnter={() => {
                  const { x, y } = toClient(p[0], p[1]);
                  onHover(c.id, x, y);
                }}
                onMouseLeave={() => onHover(null)}
                onClick={() => onSelect(c.id)}
              >
                {isSel && (
                  <circle cx={p[0]} cy={p[1]} r={r + (guidedMode ? 10 : 5)}
                    fill="none" stroke={guidedMode ? 'var(--weak)' : 'var(--accent)'} strokeWidth="2" opacity="0.8"
                    style={{ transition: 'r 300ms' }} />
                )}
                {isGuidedSynonym && (
                  <circle cx={p[0]} cy={p[1]} r={r + 5}
                    fill="none" stroke="var(--accent)" strokeWidth="1.5" opacity="0.5"
                    strokeDasharray="4 3"
                    style={{ transition: 'r 300ms, opacity 400ms' }} />
                )}
                {isHov && !isSel && !isGuidedSynonym && (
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
                  fontSize={labelSize}
                  fontWeight={labelWeight}
                  fontFamily="var(--f-display)"
                  fill={isFocused ? 'var(--ink)' : isGuidedSynonym ? 'var(--ink)' : isSel ? 'var(--ink)' : 'var(--ink-2)'}
                  fontStyle={m == null ? 'italic' : 'normal'}
                  style={{ pointerEvents: 'none', transition: 'font-size 300ms, opacity 400ms' }}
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
