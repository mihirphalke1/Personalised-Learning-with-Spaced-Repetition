import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { LearnerPicker } from "@/components/LearnerPicker";
import { Badge } from "@/components/ui/Badge";
import { Card, CardHeader } from "@/components/ui/Card";
import { ProgressBar } from "@/components/ui/ProgressBar";
import { api } from "@/lib/api";
import { useLearnerStore } from "@/lib/store";
import { formatFixed, formatPercent } from "@/lib/utils";

export function AnalyticsPage() {
  const learnerId = useLearnerStore((s) => s.learnerId);
  const { data, isLoading, error } = useQuery({
    queryKey: ["analytics", learnerId],
    queryFn: () => api.getAnalytics(learnerId),
    retry: false,
  });

  const chart = useMemo(() => {
    if (!data?.by_concept) return [];
    return [...data.by_concept]
      .sort((a, b) => a.p_recall - b.p_recall)
      .slice(0, 20)
      .map((c) => ({
        name: c.label ?? `c${c.concept_id}`,
        pRecall: Math.round(c.p_recall * 100),
        stability: Number(c.stability.toFixed(2)),
      }));
  }, [data]);

  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-100">Analytics</h1>
          <p className="mt-1 text-sm text-slate-400">
            Per-concept memory state for <span className="text-brand-200">{learnerId}</span>.
          </p>
        </div>
        <LearnerPicker />
      </header>

      {isLoading ? (
        <Card>Loading analytics…</Card>
      ) : error ? (
        <Card>
          <p className="text-sm text-rose-400">{(error as Error).message}</p>
          <p className="mt-2 text-xs text-slate-500">
            The API returns 404 for learners that haven't started a session yet.
          </p>
        </Card>
      ) : data ? (
        <>
          <section className="grid gap-4 sm:grid-cols-4">
            <Card>
              <p className="text-xs uppercase tracking-wide text-slate-400">Overall recall</p>
              <p className="mt-1 text-2xl font-semibold text-slate-100">
                {formatPercent(data.overall_recall)}
              </p>
              <ProgressBar className="mt-3" value={data.overall_recall} />
            </Card>
            <Card>
              <p className="text-xs uppercase tracking-wide text-slate-400">Mastered</p>
              <p className="mt-1 text-2xl font-semibold text-emerald-300">{data.mastered}</p>
            </Card>
            <Card>
              <p className="text-xs uppercase tracking-wide text-slate-400">At risk</p>
              <p className="mt-1 text-2xl font-semibold text-rose-300">{data.at_risk}</p>
            </Card>
            <Card>
              <p className="text-xs uppercase tracking-wide text-slate-400">Total reviews</p>
              <p className="mt-1 text-2xl font-semibold text-slate-100">{data.total_reviews}</p>
            </Card>
          </section>

          <Card>
            <CardHeader
              title="Weakest concepts"
              description="Lowest p(recall) in the active memory profile."
            />
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart} layout="vertical" margin={{ left: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.15)" />
                  <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" fontSize={11} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    stroke="#94a3b8"
                    fontSize={11}
                    width={90}
                    tickFormatter={(v: string) => v.slice(0, 14)}
                  />
                  <Tooltip
                    cursor={{ fill: "rgba(148, 163, 184, 0.1)" }}
                    contentStyle={{
                      background: "#0f172a",
                      border: "1px solid #1e293b",
                      borderRadius: 12,
                      color: "#e2e8f0",
                    }}
                    formatter={(v: number) => `${v}%`}
                  />
                  <Bar dataKey="pRecall" radius={[0, 6, 6, 0]}>
                    {chart.map((entry, idx) => (
                      <Cell
                        key={`cell-${idx}`}
                        fill={
                          entry.pRecall >= 80
                            ? "#10b981"
                            : entry.pRecall >= 50
                              ? "#facc15"
                              : "#f43f5e"
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <CardHeader title="All concepts" description={`${data.by_concept.length} rows`} />
            <div className="max-h-96 overflow-y-auto scrollbar-thin">
              <table className="w-full text-sm">
                <thead className="sticky top-0 bg-slate-900/95 text-left text-xs uppercase tracking-wider text-slate-500 backdrop-blur">
                  <tr>
                    <th className="py-2 pr-4 font-medium">Concept</th>
                    <th className="py-2 pr-4 font-medium">p(recall)</th>
                    <th className="py-2 pr-4 font-medium">Stability</th>
                    <th className="py-2 pr-4 font-medium">Reviews</th>
                    <th className="py-2 pr-4 font-medium">Correct</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {data.by_concept.map((c) => (
                    <tr key={c.concept_id} className="text-slate-200">
                      <td className="py-2 pr-4">
                        {c.label ?? `Concept ${c.concept_id}`}
                        <span className="ml-1 text-xs text-slate-500">#{c.concept_id}</span>
                      </td>
                      <td className="py-2 pr-4">
                        <Badge
                          tone={c.p_recall >= 0.8 ? "emerald" : c.p_recall >= 0.5 ? "amber" : "rose"}
                        >
                          {formatPercent(c.p_recall, 0)}
                        </Badge>
                      </td>
                      <td className="py-2 pr-4">{formatFixed(c.stability, 2)}</td>
                      <td className="py-2 pr-4">{c.n_reviews}</td>
                      <td className="py-2 pr-4">{c.n_correct}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      ) : null}
    </div>
  );
}
