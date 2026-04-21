import { BarChart3, Brain, GitBranch, LayoutDashboard, Sparkles } from "lucide-react";
import { NavLink } from "react-router-dom";

import { useLearnerStore } from "@/lib/store";
import { cn } from "@/lib/utils";

const NAV = [
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/session", label: "Session", icon: Sparkles },
  { to: "/graph", label: "Knowledge Graph", icon: GitBranch },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
];

export function Sidebar() {
  const learnerId = useLearnerStore((s) => s.learnerId);

  return (
    <aside className="sticky top-0 hidden h-screen w-64 shrink-0 border-r border-slate-800/60 bg-slate-950/80 px-4 py-6 backdrop-blur sm:flex sm:flex-col">
      <div className="mb-8 flex items-center gap-2 px-2">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-brand-400 to-brand-700 shadow-md shadow-brand-500/30">
          <Brain className="h-5 w-5 text-white" />
        </div>
        <div>
          <p className="text-sm font-semibold text-slate-100">PRISM</p>
          <p className="text-[11px] uppercase tracking-wider text-slate-400">Adaptive Learning</p>
        </div>
      </div>

      <nav className="flex flex-col gap-1">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              cn(
                "flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors",
                isActive
                  ? "bg-brand-500/15 text-brand-100"
                  : "text-slate-300 hover:bg-slate-800/70 hover:text-slate-100",
              )
            }
          >
            <Icon className="h-4 w-4" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="mt-auto rounded-xl border border-slate-800/60 bg-slate-900/60 p-3 text-xs text-slate-400">
        <p className="mb-1 font-medium text-slate-300">Active learner</p>
        <p className="truncate text-brand-200">{learnerId}</p>
      </div>
    </aside>
  );
}
