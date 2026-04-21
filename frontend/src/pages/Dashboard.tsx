import { useQuery } from "@tanstack/react-query";
import { Activity, BookOpenCheck, Brain, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";

import { LearnerPicker } from "@/components/LearnerPicker";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardHeader } from "@/components/ui/Card";
import { ProgressBar } from "@/components/ui/ProgressBar";
import { api } from "@/lib/api";
import { useLearnerStore } from "@/lib/store";
import { formatPercent } from "@/lib/utils";

export function DashboardPage() {
  const learnerId = useLearnerStore((s) => s.learnerId);
  const health = useQuery({ queryKey: ["health"], queryFn: api.health });
  const stats = useQuery({ queryKey: ["graph-stats"], queryFn: api.getGraphStats });
  const analytics = useQuery({
    queryKey: ["analytics", learnerId],
    queryFn: () => api.getAnalytics(learnerId),
    enabled: !!learnerId,
    retry: false,
  });

  const overall = analytics.data?.overall_recall ?? 0;
  const mastered = analytics.data?.mastered ?? 0;
  const atRisk = analytics.data?.at_risk ?? 0;
  const totalReviews = analytics.data?.total_reviews ?? 0;

  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-sm font-medium uppercase tracking-wider text-brand-300">
            Welcome back
          </p>
          <h1 className="mt-1 text-3xl font-semibold text-slate-100">
            Ready to learn, <span className="text-brand-300">{learnerId}</span>?
          </h1>
          <p className="mt-2 max-w-xl text-sm text-slate-400">
            PRISM plans each review from a simulated forgetting curve and a PPO policy over
            your concept graph. Start a session to let it pick what you should study next.
          </p>
        </div>
        <div className="flex flex-col items-end gap-2">
          <LearnerPicker />
          <div className="flex items-center gap-2">
            {health.data?.policy_loaded ? (
              <Badge tone="emerald">Policy loaded</Badge>
            ) : (
              <Badge tone="amber">Masked random fallback</Badge>
            )}
            {health.data?.graph_loaded ? (
              <Badge tone="brand">Graph ready</Badge>
            ) : (
              <Badge tone="slate">No graph</Badge>
            )}
          </div>
        </div>
      </header>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-brand-500/15 p-2 text-brand-300">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-400">Overall recall</p>
              <p className="text-xl font-semibold text-slate-100">{formatPercent(overall)}</p>
            </div>
          </div>
          <ProgressBar className="mt-4" value={overall} />
        </Card>

        <Card>
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-emerald-500/15 p-2 text-emerald-300">
              <BookOpenCheck className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-400">Mastered</p>
              <p className="text-xl font-semibold text-slate-100">{mastered}</p>
            </div>
          </div>
          <p className="mt-4 text-xs text-slate-500">
            p(recall) ≥ 90% and at least 2 reviews
          </p>
        </Card>

        <Card>
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-rose-500/15 p-2 text-rose-300">
              <Brain className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-400">At risk</p>
              <p className="text-xl font-semibold text-slate-100">{atRisk}</p>
            </div>
          </div>
          <p className="mt-4 text-xs text-slate-500">p(recall) &lt; 50% right now</p>
        </Card>

        <Card>
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-slate-800 p-2 text-slate-300">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-400">Total reviews</p>
              <p className="text-xl font-semibold text-slate-100">{totalReviews}</p>
            </div>
          </div>
          <p className="mt-4 text-xs text-slate-500">
            Across {stats.data?.n_nodes ?? 0} concepts ·{" "}
            {stats.data?.n_edges ?? 0} prereq edges
          </p>
        </Card>
      </section>

      <Card>
        <CardHeader
          title="Start a study session"
          description="PRISM will propose concept-level actions: introduce, review, reinforce prereqs, interleave, or defer."
          right={
            <Link to="/session">
              <Button>Open session</Button>
            </Link>
          }
        />
        <div className="grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <p className="text-xs uppercase tracking-wider text-slate-500">Session length</p>
            <p className="mt-1 text-lg font-semibold text-slate-100">20 steps</p>
          </div>
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <p className="text-xs uppercase tracking-wider text-slate-500">Action space</p>
            <p className="mt-1 text-lg font-semibold text-slate-100">5 + end</p>
          </div>
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <p className="text-xs uppercase tracking-wider text-slate-500">Concepts in graph</p>
            <p className="mt-1 text-lg font-semibold text-slate-100">
              {health.data?.n_concepts ?? "—"}
            </p>
          </div>
        </div>
      </Card>
    </div>
  );
}
