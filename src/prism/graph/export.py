"""Re-export the knowledge graph as a frontend-friendly JSON blob."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict


def export_graph_json(
    graph_dir: str | Path = "data/graph",
    out_path: str | Path = "data/processed/graph_data.json",
) -> Dict[str, Any]:
    """Read ``knowledge_graph.gpickle`` and rewrite ``graph_data.json``.

    Used primarily if the raw artefacts exist but the JSON needs refreshing
    (e.g. a new learner overlay). Normally ``build_knowledge_graph`` writes
    the JSON directly.
    """
    graph_dir = Path(graph_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pickle_path = graph_dir / "knowledge_graph.gpickle"
    if not pickle_path.exists():
        raise FileNotFoundError(f"No graph pickle at {pickle_path}. Run build first.")

    with open(pickle_path, "rb") as f:
        graph = pickle.load(f)

    data = {
        "nodes": [
            {
                "id": int(cid),
                "label": graph.nodes[cid].get("name", f"Concept {cid}"),
                "difficulty": float(graph.nodes[cid].get("difficulty", 0.5)),
                "initial_stability": float(graph.nodes[cid].get("initial_stability", 5.0)),
                "n_attempts": int(graph.nodes[cid].get("n_attempts", 0)),
            }
            for cid in sorted(graph.nodes())
        ],
        "edges": [
            {
                "source": int(u),
                "target": int(v),
                "weight": float(graph[u][v].get("weight", 1.0)),
            }
            for u, v in graph.edges()
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data
