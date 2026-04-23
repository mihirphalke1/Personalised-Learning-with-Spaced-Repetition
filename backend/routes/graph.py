"""
Knowledge graph API routes.
"""

from fastapi import APIRouter
from backend.models import GraphData
from backend.engine.graph import get_full_graph, get_cluster_words, get_all_clusters

router = APIRouter(prefix="/api/graph", tags=["graph"])


@router.get("", response_model=GraphData)
def get_graph():
    """Get full knowledge graph for D3 visualization."""
    data = get_full_graph("default")
    return GraphData(
        nodes=[{
            "id": n["id"], "word": n["word"], "cluster": n["cluster"],
            "mastery": n["mastery"], "difficulty": n["difficulty"],
            "stability": n["stability"], "meaning": n["meaning"], "phonetic": n["phonetic"],
        } for n in data["nodes"]],
        edges=[{
            "source": e["source"], "target": e["target"],
            "weight": e["weight"], "relation": e["relation"],
        } for e in data["edges"]],
        clusters=data["clusters"],
    )


@router.get("/clusters")
def list_clusters():
    """List all cluster names."""
    return {"clusters": get_all_clusters()}


@router.get("/cluster/{name}")
def get_cluster(name: str):
    """Get words in a specific cluster."""
    words = get_cluster_words(name)
    return {"cluster": name, "words": words}
