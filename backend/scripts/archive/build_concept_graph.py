#!/usr/bin/env python
"""
Build and inspect the ASSISTments concept prerequisite graph.

Usage (from backend/):
    python scripts/build_concept_graph.py              # build + save + print stats
    python scripts/build_concept_graph.py --inspect    # load saved graph and print stats
    python scripts/build_concept_graph.py --no-plot    # skip the matplotlib figure
"""

import argparse
import logging
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND))

from src.graph.concept_graph import ConceptGraph

_INTERACTIONS = _BACKEND / "data" / "processed" / "assistments_interactions.csv"
_GRAPH_PATH   = _BACKEND / "data" / "processed" / "concept_graph.pkl"
_FIGURE_PATH  = _BACKEND / "results"             / "concept_graph_stats.png"


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def build(args: argparse.Namespace) -> ConceptGraph:
    import pandas as pd
    df = pd.read_csv(_INTERACTIONS)
    cg = ConceptGraph.from_interactions(
        df,
        min_edge_students=args.min_students,
        edge_score_threshold=args.score_threshold,
    )
    cg.save(_GRAPH_PATH)
    return cg


def inspect(args: argparse.Namespace) -> ConceptGraph:
    return ConceptGraph.load(_GRAPH_PATH)


def main() -> None:
    _configure_logging()

    parser = argparse.ArgumentParser(
        description="Build or inspect the ASSISTments concept prerequisite graph."
    )
    parser.add_argument(
        "--inspect", action="store_true",
        help="Load the saved graph instead of rebuilding it.",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip saving/showing the stats figure.",
    )
    parser.add_argument(
        "--min-students", type=int, default=30,
        help="Minimum co-occurrence for data-driven edges (default: 30).",
    )
    parser.add_argument(
        "--score-threshold", type=float, default=0.75,
        help="Minimum temporal-ordering fraction for data-driven edges (default: 0.75).",
    )
    args = parser.parse_args()

    if args.inspect:
        if not _GRAPH_PATH.exists():
            print(f"No saved graph found at {_GRAPH_PATH}. Run without --inspect first.")
            sys.exit(1)
        cg = inspect(args)
    else:
        cg = build(args)

    cg.print_stats()

    if not args.no_plot:
        cg.plot_stats(save_path=_FIGURE_PATH)
    else:
        print(f"(Plot skipped. Remove --no-plot to save figure to {_FIGURE_PATH})")

    # Quick PyG sanity check.
    try:
        data = cg.to_pyg()
        print(f"\nPyG Data: x={tuple(data.x.shape)}  edge_index={tuple(data.edge_index.shape)}")
    except ImportError:
        print("\n(PyG not available for conversion check — import torch_geometric to test)")


if __name__ == "__main__":
    main()
