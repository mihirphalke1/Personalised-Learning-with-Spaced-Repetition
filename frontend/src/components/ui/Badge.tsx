import type { HTMLAttributes } from "react";

import { cn } from "@/lib/utils";

type Tone = "slate" | "brand" | "emerald" | "amber" | "rose";

const TONES: Record<Tone, string> = {
  slate: "bg-slate-800 text-slate-200 border-slate-700",
  brand: "bg-brand-500/15 text-brand-200 border-brand-500/40",
  emerald: "bg-emerald-500/15 text-emerald-200 border-emerald-500/40",
  amber: "bg-amber-500/15 text-amber-200 border-amber-500/40",
  rose: "bg-rose-500/15 text-rose-200 border-rose-500/40",
};

interface Props extends HTMLAttributes<HTMLSpanElement> {
  tone?: Tone;
}

export function Badge({ className, tone = "slate", ...props }: Props) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium",
        TONES[tone],
        className,
      )}
      {...props}
    />
  );
}
