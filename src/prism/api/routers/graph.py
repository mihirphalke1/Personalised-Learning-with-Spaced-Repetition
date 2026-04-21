"""Knowledge-graph endpoints for the frontend."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from prism.api.schemas import GraphData, GraphEdge, GraphNode, GraphStats
from prism.api.state import get_state


router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("", response_model=GraphData)
def get_graph(learner_id: Optional[str] = Query(None)) -> GraphData:
    state = get_state()
    graph = state.graph_data
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="Graph data not available. Run `scripts/run_pipeline.py --build-graph` first.",
        )

    profile = None
    if learner_id is not None:
        profile = state.profiles.get(learner_id)

    nodes = []
    for raw in graph.get("nodes", []):
        cid = int(raw["id"])
        p_recall = None
        if profile is not None and cid in profile.states:
            p_recall = float(profile.get_state(cid).recall_probability(0.0))
        nodes.append(
            GraphNode(
                id=cid,
                label=str(raw.get("label", f"Concept {cid}")),
                difficulty=float(raw.get("difficulty", 0.5)),
                initial_stability=float(raw.get("initial_stability", 5.0)),
                n_attempts=int(raw.get("n_attempts", 0)),
                p_recall=p_recall,
            )
        )
    edges = [
        GraphEdge(
            source=int(e["source"]),
            target=int(e["target"]),
            weight=float(e.get("weight", 1.0)),
        )
        for e in graph.get("edges", [])
    ]
    return GraphData(nodes=nodes, edges=edges)


@router.get("/stats", response_model=GraphStats)
def get_graph_stats() -> GraphStats:
    state = get_state()
    graph = state.graph_data
    if graph is None:
        raise HTTPException(status_code=503, detail="Graph data not available.")

    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    if not nodes:
        return GraphStats(n_nodes=0, n_edges=len(edges), avg_difficulty=0.0, avg_stability=0.0)
    avg_d = sum(float(n.get("difficulty", 0.5)) for n in nodes) / len(nodes)
    avg_s = sum(float(n.get("initial_stability", 0.0)) for n in nodes) / len(nodes)
    return GraphStats(
        n_nodes=len(nodes),
        n_edges=len(edges),
        avg_difficulty=float(avg_d),
        avg_stability=float(avg_s),
    )
