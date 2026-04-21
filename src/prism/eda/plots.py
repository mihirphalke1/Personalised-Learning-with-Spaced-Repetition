from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _savefig(fig: plt.Figure, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_hist_log_x(series: pd.Series, title: str, xlabel: str, out_path: str, *, drop_nonpositive: bool = True) -> None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if drop_nonpositive:
        s = s[s > 0]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if len(s) == 0:
        ax.text(0.5, 0.5, "No positive values to plot.", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.hist(s, bins=80, color="#4c72b0")
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    _savefig(fig, out_path)


def make_eda_plots_and_report(
    *,
    assistments_df: pd.DataFrame,
    duolingo_df: pd.DataFrame,
    eda_out_dir: str,
    overlap_summary: dict[str, Any],
    warnings: dict[str, list[str]],
    synthetic_mode: bool,
    assistments_info: dict[str, Any] | None = None,
    duolingo_info: dict[str, Any] | None = None,
    include_duolingo: bool = True,
) -> None:
    os.makedirs(eda_out_dir, exist_ok=True)

    assistments_info = assistments_info or {}
    duolingo_info = duolingo_info or {}

    # 1) response_time_s histogram (ASSISTments, log-scale)
    _plot_hist_log_x(
        assistments_df["response_time_s"],
        title="ASSISTments response time (log scale)",
        xlabel="response_time_s",
        out_path=os.path.join(eda_out_dir, "assistments_response_time_log_hist.png"),
    )

    # 2) delta_t_days histogram (Duolingo, log-scale)
    # delta_t_days can include NaNs (first occurrence), and can be 0.0 (same-day repeats).
    if include_duolingo:
        if "delta_t_days" in duolingo_df.columns:
            _plot_hist_log_x(
                duolingo_df["delta_t_days"],
                title="Duolingo delta_t_days (log scale)",
                xlabel="delta_t_days",
                out_path=os.path.join(eda_out_dir, "duolingo_delta_t_days_log_hist.png"),
            )
        else:
            fig = plt.figure(figsize=(6, 3))
            plt.text(0.5, 0.5, "Duolingo data unavailable.", ha="center")
            _savefig(fig, os.path.join(eda_out_dir, "duolingo_delta_t_days_log_hist.png"))

    # 3) per-skill correctness distribution — top 50 skills by attempt count
    if len(assistments_df) > 0:
        skill_stats = (
            assistments_df.groupby("skill_id")["correct"]
            .agg(attempts="size", mean_correctness="mean")
            .reset_index()
        )
        top = skill_stats.sort_values("attempts", ascending=False).head(50).copy()
        top = top.sort_values("attempts", ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(top)), top["mean_correctness"].values, color="#55a868")
        ax.set_title("Per-skill correctness (top 50 by attempts)")
        ax.set_ylabel("Mean correctness")
        # Avoid over-cluttering x labels: show every nth.
        labels = [str(s) for s in top["skill_id"].tolist()]
        step = max(1, len(labels) // 10)
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels([lab if i % step == 0 else "" for i, lab in enumerate(labels)], rotation=90)
        _savefig(fig, os.path.join(eda_out_dir, "assistments_skill_correctness_top50.png"))
    else:
        # Still materialize an output file for the contract.
        fig = plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "Empty assistments dataset.", ha="center")
        _savefig(fig, os.path.join(eda_out_dir, "assistments_skill_correctness_top50.png"))

    # 4) session length distribution (interactions per session)
    if len(assistments_df) > 0 and "session_id" in assistments_df.columns:
        session_len = (
            assistments_df.groupby(["user_id", "session_id"], sort=False).size().reset_index(name="n_interactions")
        )
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.hist(session_len["n_interactions"], bins=60, color="#c44e52")
        ax.set_title("Session length distribution")
        ax.set_xlabel("Interactions per session")
        ax.set_ylabel("Number of sessions")
        _savefig(fig, os.path.join(eda_out_dir, "assistments_session_length_hist.png"))
    else:
        fig = plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "Missing session features.", ha="center")
        _savefig(fig, os.path.join(eda_out_dir, "assistments_session_length_hist.png"))

    # 5) fatigue_proxy vs correctness
    if len(assistments_df) > 0:
        plot_df = assistments_df.copy()
        plot_df = plot_df[np.isfinite(plot_df["fatigue_proxy"]) & np.isfinite(plot_df["correct"])]
        if len(plot_df) > 0:
            bins = np.linspace(0.0, 1.0, 21)
            plot_df["fatigue_bin"] = pd.cut(plot_df["fatigue_proxy"], bins=bins, include_lowest=True)
            binned = plot_df.groupby("fatigue_bin", observed=False)["correct"].mean()
            centers = []
            for interval in binned.index:
                centers.append((interval.left + interval.right) / 2)
            fig, ax = plt.subplots(figsize=(8, 4.8))
            ax.plot(centers, binned.values, marker="o", linewidth=2, color="#8172b2")
            ax.set_title("Fatigue proxy vs correctness (binned)")
            ax.set_xlabel("fatigue_proxy (binned)")
            ax.set_ylabel("Mean correctness")
            _savefig(fig, os.path.join(eda_out_dir, "assistments_fatigue_vs_correctness.png"))
        else:
            fig = plt.figure(figsize=(6, 3))
            plt.text(0.5, 0.5, "No valid fatigue values.", ha="center")
            _savefig(fig, os.path.join(eda_out_dir, "assistments_fatigue_vs_correctness.png"))
    else:
        fig = plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "Empty assistments dataset.", ha="center")
        _savefig(fig, os.path.join(eda_out_dir, "assistments_fatigue_vs_correctness.png"))

    # 6) Rolling accuracy over session position
    if len(assistments_df) > 0:
        per_user_pos = (
            assistments_df.groupby(["user_id", "session_position"], sort=False)["rolling_accuracy_5"]
            .mean()
            .reset_index()
        )
        pos_mean = per_user_pos.groupby("session_position")["rolling_accuracy_5"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(pos_mean["session_position"], pos_mean["rolling_accuracy_5"], marker="o", color="#2a9d8f")
        ax.set_title("Rolling accuracy over session position")
        ax.set_xlabel("session_position")
        ax.set_ylabel("Mean rolling_accuracy_5")
        _savefig(fig, os.path.join(eda_out_dir, "assistments_rolling_accuracy_by_session_position.png"))
    else:
        fig = plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "Empty assistments dataset.", ha="center")
        _savefig(fig, os.path.join(eda_out_dir, "assistments_rolling_accuracy_by_session_position.png"))

    # EDA report markdown
    report_path = os.path.join(eda_out_dir, "EDA_report.md")
    lines: list[str] = []
    lines.append("# PRISM Phase 1 EDA Report\n")
    if synthetic_mode:
        lines.append("> Note: inputs were missing, so outputs were generated from tiny synthetic datasets to satisfy the output contract.\n")

    # Assistments summary
    lines.append("## ASSISTments (cleaned)\n")
    lines.append(f"- Shape: {assistments_df.shape}\n")
    lines.append("\n### Null counts (top)\n")
    nulls = assistments_df.isna().sum().sort_values(ascending=False).head(20)
    lines.append("".join([f"- {idx}: {val}\n" for idx, val in nulls.items()]))
    if assistments_info:
        lines.append("\n### Cleaning / filtering summary\n")
        for k, v in assistments_info.items():
            if k == "warnings":
                continue
            lines.append(f"- {k}: {v}\n")
        if assistments_info.get("warnings"):
            lines.append("\n### Warnings\n")
            for w in assistments_info["warnings"]:
                lines.append(f"- {w}\n")

    # Correct distribution
    if "correct" in assistments_df.columns and len(assistments_df) > 0:
        vc = assistments_df["correct"].value_counts(dropna=False)
        lines.append("\n### Correct distribution\n")
        lines.append("".join([f"- correct={idx}: {val}\n" for idx, val in vc.items()]))

    if include_duolingo:
        # Duolingo summary
        lines.append("\n## Duolingo SLAM (cleaned)\n")
        lines.append(f"- Shape: {duolingo_df.shape}\n")
        lines.append("\n### Null counts (top)\n")
        dnulls = duolingo_df.isna().sum().sort_values(ascending=False).head(20)
        lines.append("".join([f"- {idx}: {val}\n" for idx, val in dnulls.items()]))
        if duolingo_info:
            lines.append("\n### Parsing / cleaning summary\n")
            for k, v in duolingo_info.items():
                if k == "warnings":
                    continue
                lines.append(f"- {k}: {v}\n")
            if duolingo_info.get("warnings"):
                lines.append("\n### Warnings\n")
                for w in duolingo_info["warnings"]:
                    lines.append(f"- {w}\n")

        # Distributions requested by phase spec
        if len(duolingo_df) > 0:
            lines.append("\n### p_recall distribution\n")
            lines.append("".join([f"- {stat}: {val}\n" for stat, val in duolingo_df["p_recall"].describe().to_dict().items()]))
            if "delta_t_days" in duolingo_df.columns:
                delta = pd.to_numeric(duolingo_df["delta_t_days"], errors="coerce")
                lines.append("\n### delta_t_days distribution\n")
                lines.append(f"- NaN count: {int(delta.isna().sum())}\n")
                if duolingo_info.get("delta_t_days_distribution"):
                    for stat, val in duolingo_info["delta_t_days_distribution"].items():
                        # describe() uses numpy types; keep output simple.
                        lines.append(f"- {stat}: {val}\n")

    # Cross-dataset alignment
    lines.append("\n## Cross-dataset alignment\n")
    lines.append(f"- assistments concepts: {overlap_summary['assistments_concepts']}\n")
    if include_duolingo:
        lines.append(f"- duolingo concepts: {overlap_summary['duolingo_concepts']}\n")
    lines.append(f"- overlap_concept_keys_count: {overlap_summary['overlap_concept_keys_count']}\n")
    if overlap_summary.get("overlap_concept_keys_sample"):
        lines.append("- overlap_concept_keys_sample: " + ", ".join(overlap_summary["overlap_concept_keys_sample"]) + "\n")

    # Plots list
    lines.append("\n## Saved plots\n")
    plot_files = [
        "assistments_response_time_log_hist.png",
        "assistments_skill_correctness_top50.png",
        "assistments_session_length_hist.png",
        "assistments_fatigue_vs_correctness.png",
        "assistments_rolling_accuracy_by_session_position.png",
    ]
    if include_duolingo:
        plot_files.insert(1, "duolingo_delta_t_days_log_hist.png")
    lines.append("".join([f"- {f}\n" for f in plot_files]))

    # Write report
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))

    # Also echo plot paths for easier debugging.
    print("EDA report written to:", report_path)

