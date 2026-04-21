import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { Check, ChevronRight, RotateCw, X } from "lucide-react";
import { useState } from "react";

import { LearnerPicker } from "@/components/LearnerPicker";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardHeader } from "@/components/ui/Card";
import { ProgressBar } from "@/components/ui/ProgressBar";
import { api } from "@/lib/api";
import { useLearnerStore } from "@/lib/store";
import type { SessionAction, SessionResult } from "@/lib/types";
import { formatFixed } from "@/lib/utils";

interface Log {
  step: number;
  action: SessionAction;
  correct: boolean;
  reward: number;
}

const ACTION_TONES: Record<string, "brand" | "emerald" | "amber" | "rose" | "slate"> = {
  review: "brand",
  introduce: "emerald",
  reinforce_prereq: "amber",
  interleave: "brand",
  defer: "slate",
  end_session: "rose",
};

export function SessionPage() {
  const queryClient = useQueryClient();
  const learnerId = useLearnerStore((s) => s.learnerId);
  const [session, setSession] = useState<SessionResult | null>(null);
  const [log, setLog] = useState<Log[]>([]);
  const [responseTime, setResponseTime] = useState<number>(5);

  const startMut = useMutation({
    mutationFn: () => api.startSession({ learner_id: learnerId, max_steps: 20 }),
    onSuccess: (data) => {
      setSession(data);
      setLog([]);
    },
  });

  const stepMut = useMutation({
    mutationFn: (correct: boolean) =>
      api.stepSession({
        session_id: session!.session_id,
        correct,
        response_time_s: responseTime,
      }),
    onSuccess: (data) => {
      setSession(data);
      if (data.last_action) {
        setLog((prev) => [
          {
            step: data.step,
            action: data.last_action!,
            correct: data.info?.correct === 1 || data.reward > 0,
            reward: data.reward,
          },
          ...prev,
        ]);
      }
      if (data.done) {
        void queryClient.invalidateQueries({ queryKey: ["analytics", learnerId] });
      }
    },
  });

  const next = session?.next_action;
  const totalReward = log.reduce((acc, l) => acc + l.reward, 0);

  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-100">Study session</h1>
          <p className="mt-1 text-sm text-slate-400">
            PRISM picks the next action; you report whether you recalled correctly.
          </p>
        </div>
        <LearnerPicker />
      </header>

      <Card>
        <CardHeader
          title={session ? `Session ${session.session_id.slice(0, 8)}` : "No active session"}
          description={
            session
              ? `Step ${session.step} of ${session.max_steps} · cumulative reward ${formatFixed(totalReward, 2)}`
              : "Start a session so PRISM can recommend your first action."
          }
          right={
            <div className="flex items-center gap-2">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => startMut.mutate()}
                disabled={startMut.isPending}
              >
                <RotateCw className="h-4 w-4" />
                {session ? "Restart" : "Start"}
              </Button>
            </div>
          }
        />
        {session ? (
          <ProgressBar value={session.step} max={session.max_steps} />
        ) : null}
        {startMut.isError ? (
          <p className="mt-4 text-sm text-rose-400">{(startMut.error as Error).message}</p>
        ) : null}
      </Card>

      {session ? (
        <Card>
          <CardHeader title="Next recommended action" />
          <AnimatePresence mode="wait">
            {next ? (
              <motion.div
                key={`${session.step}-${next.concept_id}-${next.action_type}`}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
                className="flex flex-col gap-6 rounded-xl border border-slate-800/60 bg-gradient-to-br from-slate-900 to-slate-950 p-6"
              >
                <div className="flex flex-wrap items-center gap-3">
                  <Badge tone={ACTION_TONES[next.action_type] ?? "slate"} className="capitalize">
                    {next.action_type.replace(/_/g, " ")}
                  </Badge>
                  <span className="text-sm text-slate-500">Step {session.step + 1}</span>
                </div>
                <div>
                  <p className="text-xs uppercase tracking-wider text-slate-500">Concept</p>
                  <p className="mt-1 text-2xl font-semibold text-slate-100">
                    {next.concept_label ?? `Concept ${next.concept_id}`}
                  </p>
                  <p className="text-sm text-slate-500">id = {next.concept_id}</p>
                </div>

                <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                  <label className="text-xs text-slate-400">
                    Response time (s)
                    <input
                      type="number"
                      min={0}
                      step={0.5}
                      value={responseTime}
                      onChange={(e) => setResponseTime(Number(e.target.value))}
                      className="ml-2 w-24 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                    />
                  </label>
                  <div className="flex gap-2">
                    <Button
                      variant="success"
                      onClick={() => stepMut.mutate(true)}
                      disabled={stepMut.isPending || session.done}
                    >
                      <Check className="h-4 w-4" /> I got it right
                    </Button>
                    <Button
                      variant="danger"
                      onClick={() => stepMut.mutate(false)}
                      disabled={stepMut.isPending || session.done}
                    >
                      <X className="h-4 w-4" /> I forgot
                    </Button>
                  </div>
                </div>
              </motion.div>
            ) : (
              <p className="text-sm text-slate-400">Session complete. Review the log below.</p>
            )}
          </AnimatePresence>
          {stepMut.isError ? (
            <p className="mt-4 text-sm text-rose-400">{(stepMut.error as Error).message}</p>
          ) : null}
        </Card>
      ) : null}

      {log.length ? (
        <Card>
          <CardHeader title="Action log" description={`${log.length} steps taken`} />
          <ul className="flex flex-col gap-2">
            {log.map((entry) => (
              <li
                key={`${entry.step}-${entry.action.concept_id}`}
                className="flex items-center justify-between gap-4 rounded-lg border border-slate-800/60 bg-slate-900/40 px-4 py-2 text-sm"
              >
                <div className="flex items-center gap-3">
                  <span className="w-8 font-mono text-xs text-slate-500">#{entry.step}</span>
                  <Badge tone={ACTION_TONES[entry.action.action_type] ?? "slate"} className="capitalize">
                    {entry.action.action_type.replace(/_/g, " ")}
                  </Badge>
                  <span className="text-slate-200">
                    {entry.action.concept_label ?? `Concept ${entry.action.concept_id}`}
                  </span>
                </div>
                <div className="flex items-center gap-3 text-xs text-slate-400">
                  <span>reward {formatFixed(entry.reward, 2)}</span>
                  <ChevronRight className="h-3 w-3 text-slate-600" />
                </div>
              </li>
            ))}
          </ul>
        </Card>
      ) : null}
    </div>
  );
}
