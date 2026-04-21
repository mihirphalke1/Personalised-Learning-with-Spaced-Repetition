import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";

import { LearnerPicker } from "@/components/LearnerPicker";
import { Badge } from "@/components/ui/Badge";
import { Card, CardHeader } from "@/components/ui/Card";
import { api } from "@/lib/api";
import { useLearnerStore } from "@/lib/store";
import type { GraphData, GraphNode } from "@/lib/types";
import { formatFixed, formatPercent } from "@/lib/utils";

function layoutForce(graph: GraphData, width: number, height: number) {
  const nodes = graph.nodes.map((n, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, graph.nodes.length);
    const radius = Math.min(width, height) * 0.4;
    return {
      ...n,
      x: width / 2 + Math.cos(angle) * radius,
      y: height / 2 + Math.sin(angle) * radius,
    };
  });
  const index = new Map(nodes.map((n) => [n.id, n]));
  const edges = graph.edges
    .map((e) => ({
      ...e,
      a: index.get(e.source),
      b: index.get(e.target),
    }))
    .filter((e) => e.a && e.b);
  return { nodes, edges };
}

function nodeColor(node: GraphNode): string {
  const p = node.p_recall ?? null;
  if (p === null) {
    return `hsl(${210 - node.difficulty * 180}, 60%, 55%)`;
  }
  if (p >= 0.8) return "#10b981";
  if (p >= 0.5) return "#facc15";
  return "#f43f5e";
}

export function GraphPage() {
  const learnerId = useLearnerStore((s) => s.learnerId);
  const [selected, setSelected] = useState<GraphNode | null>(null);
  const [overlay, setOverlay] = useState(true);

  const { data, isLoading, error } = useQuery({
    queryKey: ["graph", overlay ? learnerId : null],
    queryFn: () => api.getGraph(overlay ? learnerId : undefined),
  });
  const stats = useQuery({ queryKey: ["graph-stats"], queryFn: api.getGraphStats });

  const view = useMemo(() => {
    if (!data) return null;
    return layoutForce(data, 760, 520);
  }, [data]);

  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-100">Knowledge graph</h1>
          <p className="mt-1 text-sm text-slate-400">
            Concept nodes with prerequisite edges inferred from ASSISTments co-occurrence.
          </p>
        </div>
        <LearnerPicker />
      </header>

      <div className="grid gap-4 sm:grid-cols-4">
        <Card className="sm:col-span-1">
          <CardHeader title="Stats" />
          <dl className="flex flex-col gap-3 text-sm">
            <div className="flex items-center justify-between">
              <dt className="text-slate-400">Nodes</dt>
              <dd className="font-medium text-slate-100">{stats.data?.n_nodes ?? "—"}</dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-slate-400">Edges</dt>
              <dd className="font-medium text-slate-100">{stats.data?.n_edges ?? "—"}</dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-slate-400">Avg difficulty</dt>
              <dd className="font-medium text-slate-100">
                {formatFixed(stats.data?.avg_difficulty, 2)}
              </dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-slate-400">Avg stability</dt>
              <dd className="font-medium text-slate-100">
                {formatFixed(stats.data?.avg_stability, 2)}
              </dd>
            </div>
          </dl>

          <label className="mt-4 flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={overlay}
              onChange={(e) => setOverlay(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-brand-500 focus:ring-brand-500"
            />
            Overlay p(recall) for {learnerId}
          </label>
        </Card>

        <Card className="sm:col-span-3">
          <CardHeader
            title="Concept graph"
            description="Green = strong recall, yellow = borderline, red = at risk. Grayscale = no learner overlay."
          />
          <div className="relative h-[520px] w-full overflow-hidden rounded-xl border border-slate-800/60 bg-slate-950/60">
            {isLoading ? (
              <p className="p-6 text-sm text-slate-400">Loading graph…</p>
            ) : error ? (
              <p className="p-6 text-sm text-rose-400">{(error as Error).message}</p>
            ) : view ? (
              <svg viewBox="0 0 760 520" className="h-full w-full">
                {view.edges.map((e, idx) => (
                  <line
                    key={`e-${idx}`}
                    x1={e.a!.x}
                    y1={e.a!.y}
                    x2={e.b!.x}
                    y2={e.b!.y}
                    stroke="rgba(148, 163, 184, 0.2)"
                    strokeWidth={Math.max(0.5, e.weight * 2)}
                  />
                ))}
                {view.nodes.map((n) => {
                  const active = selected?.id === n.id;
                  return (
                    <g
                      key={n.id}
                      transform={`translate(${n.x}, ${n.y})`}
                      onClick={() => setSelected(n)}
                      className="cursor-pointer"
                    >
                      <circle
                        r={active ? 11 : 7}
                        fill={nodeColor(n)}
                        stroke={active ? "#f8fafc" : "rgba(15, 23, 42, 0.7)"}
                        strokeWidth={active ? 2 : 1}
                      />
                    </g>
                  );
                })}
              </svg>
            ) : null}
          </div>
        </Card>
      </div>

      {selected ? (
        <Card>
          <CardHeader
            title={selected.label}
            description={`Concept id ${selected.id}`}
            right={
              <Badge
                tone={
                  selected.p_recall === null || selected.p_recall === undefined
                    ? "slate"
                    : selected.p_recall >= 0.8
                      ? "emerald"
                      : selected.p_recall >= 0.5
                        ? "amber"
                        : "rose"
                }
              >
                p(recall){" "}
                {selected.p_recall === null || selected.p_recall === undefined
                  ? "—"
                  : formatPercent(selected.p_recall)}
              </Badge>
            }
          />
          <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
            <div>
              <dt className="text-xs uppercase text-slate-500">Difficulty</dt>
              <dd className="font-medium text-slate-100">{formatFixed(selected.difficulty, 2)}</dd>
            </div>
            <div>
              <dt className="text-xs uppercase text-slate-500">Initial stability</dt>
              <dd className="font-medium text-slate-100">
                {formatFixed(selected.initial_stability, 2)}
              </dd>
            </div>
            <div>
              <dt className="text-xs uppercase text-slate-500">Attempts (population)</dt>
              <dd className="font-medium text-slate-100">{selected.n_attempts}</dd>
            </div>
            <div>
              <dt className="text-xs uppercase text-slate-500">p(recall)</dt>
              <dd className="font-medium text-slate-100">
                {selected.p_recall === null || selected.p_recall === undefined
                  ? "—"
                  : formatPercent(selected.p_recall, 1)}
              </dd>
            </div>
          </dl>
        </Card>
      ) : null}
    </div>
  );
}
