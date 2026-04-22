"""
Knowledge graph operations for synonym/antonym word relationships.
"""

from backend.database import get_db
import json


def get_neighbors(word_id: str) -> list[dict]:
    """Get all synonym/antonym neighbors of a word with edge weights."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT
                CASE WHEN e.source_id = ? THEN e.target_id ELSE e.source_id END as neighbor_id,
                e.weight, e.relation,
                w.word, w.cluster
            FROM word_edges e
            JOIN words w ON w.id = CASE WHEN e.source_id = ? THEN e.target_id ELSE e.source_id END
            WHERE e.source_id = ? OR e.target_id = ?
        """, (word_id, word_id, word_id, word_id)).fetchall()
    return [dict(r) for r in rows]


def get_cluster_words(cluster: str) -> list[dict]:
    """Get all words in a given cluster."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM words WHERE cluster = ? ORDER BY word",
            (cluster,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_clusters() -> list[str]:
    """Get list of all cluster names."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT DISTINCT cluster FROM words ORDER BY cluster"
        ).fetchall()
    return [r["cluster"] for r in rows]


def get_weak_cluster(user_id: str = "default") -> str | None:
    """Find the cluster with lowest average retention."""
    from backend.engine.memory import retrievability, days_since
    with get_db() as conn:
        rows = conn.execute("""
            SELECT w.cluster, ws.stability, ws.last_reviewed
            FROM word_states ws
            JOIN words w ON w.id = ws.word_id
            WHERE ws.user_id = ? AND ws.repetitions > 0
        """, (user_id,)).fetchall()

    if not rows:
        return None

    cluster_scores: dict[str, list[float]] = {}
    for r in rows:
        c = r["cluster"]
        elapsed = days_since(r["last_reviewed"])
        ret = retrievability(r["stability"] or 1.0, elapsed)
        cluster_scores.setdefault(c, []).append(ret)

    # Find cluster with lowest average
    worst = None
    worst_avg = 2.0
    for c, scores in cluster_scores.items():
        avg = sum(scores) / len(scores)
        if avg < worst_avg:
            worst_avg = avg
            worst = c
    return worst


def get_full_graph(user_id: str = "default") -> dict:
    """Get the full knowledge graph with mastery coloring for visualization."""
    from backend.engine.memory import retrievability, days_since
    with get_db() as conn:
        words = conn.execute("SELECT * FROM words ORDER BY cluster, word").fetchall()
        edges = conn.execute("SELECT * FROM word_edges").fetchall()
        states = conn.execute(
            "SELECT * FROM word_states WHERE user_id = ?", (user_id,)
        ).fetchall()

    state_map = {s["word_id"]: dict(s) for s in states}

    nodes = []
    for w in words:
        s = state_map.get(w["id"], {})
        elapsed = days_since(s.get("last_reviewed"))
        stab = s.get("stability", 0)
        mastery = retrievability(stab, elapsed) if stab > 0 else None
        
        meaning = None
        if w["definitions"]:
            try:
                defs = json.loads(w["definitions"])
                if defs:
                    meaning = defs[0]
            except Exception:
                pass
                
        nodes.append({
            "id": w["id"],
            "word": w["word"],
            "cluster": w["cluster"],
            "mastery": round(mastery, 3) if mastery is not None else None,
            "difficulty": w["difficulty"],
            "stability": stab,
            "meaning": meaning,
            "phonetic": w["phonetic"],
        })

    edge_list = [
        {"source": e["source_id"], "target": e["target_id"],
         "weight": e["weight"], "relation": e["relation"]}
        for e in edges
    ]

    clusters = list(set(w["cluster"] for w in words))
    return {"nodes": nodes, "edges": edge_list, "clusters": sorted(clusters)}
