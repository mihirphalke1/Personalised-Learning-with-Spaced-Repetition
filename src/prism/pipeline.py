from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from prism.data.assistments import load_and_clean_assistments
from prism.data.duolingo_slam import load_and_parse_duolingo_slam
from prism.data.vocab import build_concept_vocab, summarize_concept_sources
from prism.eda.plots import make_eda_plots_and_report


@dataclass(frozen=True)
class PipelinePaths:
    assistments_out_parquet: str
    duolingo_out_parquet: str
    vocab_out_json: str
    eda_out_dir: str


def _ensure_dirs(paths: list[str]) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def run_pipeline(
    assistments_csv: str | None,
    duolingo_train_path: str | None,
    *,
    out_dir: str = "data",
    synthetic_if_missing: bool = True,
    assistments_only: bool = False,
    calibrate_memory: bool = False,
    build_graph: bool = False,
) -> dict[str, Any]:
    """
    Runs the PRISM data-preparation pipeline:
    - ASSISTments cleaning + feature engineering
    - Duolingo SLAM parsing + feature engineering
    - unified concept vocabulary
    - EDA plots + EDA report
    - (optional) memory-parameter calibration
    - (optional) knowledge-graph construction
    """

    data_dir = os.path.join(out_dir, "")
    processed_dir = os.path.join(data_dir, "processed")
    eda_dir = os.path.join(data_dir, "eda")
    raw_dir = os.path.join(data_dir, "raw")

    _ensure_dirs([processed_dir, eda_dir, raw_dir])

    paths = PipelinePaths(
        assistments_out_parquet=os.path.join(processed_dir, "assistments_clean.parquet"),
        duolingo_out_parquet=os.path.join(processed_dir, "duolingo_clean.parquet"),
        vocab_out_json=os.path.join(processed_dir, "concept_vocab.json"),
        eda_out_dir=eda_dir,
    )

    warnings: dict[str, list[str]] = {"assistments": [], "duolingo": [], "vocab": [], "eda": []}
    assistments_info: dict[str, Any] = {}
    duolingo_info: dict[str, Any] = {}
    synthetic_mode = False

    if assistments_csv is None:
        warnings["assistments"].append("No assistments_csv provided.")
    if duolingo_train_path is None and not assistments_only:
        warnings["duolingo"].append("No duolingo_train_path provided.")

    # Auto-discover assistments CSV if not explicitly provided.
    if assistments_csv is None:
        candidates = sorted(glob.glob(os.path.join(data_dir, "raw", "assistments", "*.csv")))
        if candidates:
            assistments_csv = candidates[0]
            print(f"Auto-discovered ASSISTments CSV: {assistments_csv}")

    # If raw data is missing, fall back to tiny synthetic examples so that the
    # output contracts still materialize (useful for CI/smoke runs).
    if assistments_only:
        all_missing = assistments_csv is None or not os.path.exists(assistments_csv)
    else:
        all_missing = (assistments_csv is None or not os.path.exists(assistments_csv)) and (
            duolingo_train_path is None or not os.path.exists(duolingo_train_path)
        )
    if all_missing:
        if not synthetic_if_missing:
            raise FileNotFoundError("Neither dataset input file exists and synthetic_if_missing=False.")
        synthetic_mode = True

    if assistments_csv is None or not os.path.exists(assistments_csv):
        if synthetic_if_missing:
            assistments_df, assistments_info = load_and_clean_assistments(path=None, synthetic=True)
        else:
            raise FileNotFoundError(f"Assistments CSV not found: {assistments_csv}")
    else:
        assistments_df, assistments_info = load_and_clean_assistments(path=assistments_csv, synthetic=False)
    warnings["assistments"].extend(assistments_info.get("warnings", []))

    if assistments_only:
        duolingo_df = pd.DataFrame(
            columns=[
                "user_id",
                "days",
                "delta_t_days",
                "lexeme_id",
                "p_recall",
                "session_type",
                "is_review",
                "countries",
                "client",
                "n_attempts",
                "n_correct",
                "last_seen_days",
            ]
        )
        duolingo_info["warnings"] = ["Skipped because assistments_only=True."]
    elif duolingo_train_path is None or not os.path.exists(duolingo_train_path):
        if synthetic_if_missing:
            duolingo_df, duolingo_info = load_and_parse_duolingo_slam(path=None, synthetic=True)
        else:
            raise FileNotFoundError(f"Duolingo SLAM train file not found: {duolingo_train_path}")
    else:
        duolingo_df, duolingo_info = load_and_parse_duolingo_slam(path=duolingo_train_path, synthetic=False)
    warnings["duolingo"].extend(duolingo_info.get("warnings", []))

    # Build concept vocabulary and overlap summary.
    vocab = build_concept_vocab(assistments_df, duolingo_df)
    overlap_summary = summarize_concept_sources(vocab)

    with open(paths.vocab_out_json, "w", encoding="utf-8") as f:
        json.dump(vocab, f)

    assistments_df.to_parquet(paths.assistments_out_parquet, index=False)
    if not assistments_only:
        duolingo_df.to_parquet(paths.duolingo_out_parquet, index=False)

    make_eda_plots_and_report(
        assistments_df=assistments_df,
        duolingo_df=duolingo_df,
        eda_out_dir=paths.eda_out_dir,
        overlap_summary=overlap_summary,
        warnings=warnings,
        synthetic_mode=synthetic_mode,
        assistments_info=assistments_info,
        duolingo_info=duolingo_info,
        include_duolingo=not assistments_only,
    )

    result = {
        "synthetic_mode": synthetic_mode,
        "assistments_shape": tuple(assistments_df.shape),
        "duolingo_shape": tuple(duolingo_df.shape),
        "concept_count": len(vocab["assistments"]) + len(vocab["duolingo"]),
        "vocab_sources_summary": overlap_summary,
        "warnings": warnings,
        "assistments_only": assistments_only,
    }

    if calibrate_memory:
        from prism.memory.calibrate import calibrate_memory_params

        params = calibrate_memory_params(
            duolingo_parquet=paths.duolingo_out_parquet,
            out_path=os.path.join(processed_dir, "memory_params.json"),
        )
        result["memory_params"] = {
            "S_population_mean": params["S_population_mean"],
            "S_population_std": params["S_population_std"],
            "fit_success": params["fit_success"],
            "n_observations": params["n_observations"],
        }

    if build_graph:
        from prism.graph.build import build_knowledge_graph

        graph_res = build_knowledge_graph(data_dir=out_dir)
        result["graph"] = {
            "n_nodes": graph_res.n_nodes,
            "n_prereq_edges": graph_res.n_prereq_edges,
            "n_cooccurrence_edges": graph_res.n_cooccurrence_edges,
            "cooc_threshold": graph_res.cooc_threshold,
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assistments_csv", default=None, help="Path to assistments skill_builder_data CSV.")
    parser.add_argument(
        "--duolingo_train_path",
        default=None,
        help="Path to duolingo en_es.slam.*.train file (or similar).",
    )
    parser.add_argument("--out_dir", default="data", help="Output directory prefix (default: data).")
    parser.add_argument(
        "--no-synthetic-if-missing",
        action="store_true",
        help="Fail instead of creating synthetic outputs when inputs are missing.",
    )
    parser.add_argument(
        "--assistments-only",
        action="store_true",
        help="Run only the ASSISTments pipeline and skip Duolingo parsing.",
    )
    parser.add_argument(
        "--calibrate-memory",
        action="store_true",
        help="Fit population memory stability from Duolingo SLAM data and write memory_params.json.",
    )
    parser.add_argument(
        "--build-graph",
        action="store_true",
        help="Construct the knowledge graph (concept_stats + NetworkX + PyG + graph_data.json).",
    )
    args = parser.parse_args()

    result = run_pipeline(
        args.assistments_csv,
        args.duolingo_train_path,
        out_dir=args.out_dir,
        synthetic_if_missing=not args.no_synthetic_if_missing,
        assistments_only=args.assistments_only,
        calibrate_memory=args.calibrate_memory,
        build_graph=args.build_graph,
    )
    print("PRISM pipeline complete.")
    print("Assistments shape:", result["assistments_shape"])
    if result.get("assistments_only"):
        print("Duolingo shape: skipped (assistments_only=True)")
    else:
        print("Duolingo shape:", result["duolingo_shape"])
    print("Total concepts (unified vocab):", result["concept_count"])
    if result.get("synthetic_mode"):
        print("Warning: synthetic_mode=True (raw inputs missing).")
    if "memory_params" in result:
        print("Memory params:", result["memory_params"])
    if "graph" in result:
        print("Knowledge graph:", result["graph"])
    if warnings := result.get("warnings"):
        print("Warnings:", warnings)


if __name__ == "__main__":
    main()

