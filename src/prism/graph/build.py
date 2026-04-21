"""
Build the PRISM knowledge graph from ASSISTments interactions.

The graph is constructed in three stages:

1. Compute per-concept statistics (difficulty, initial stability, attempt counts).
2. Compute session-level concept co-occurrence and threshold weak ties out.
3. Infer prerequisite direction via per-user accuracy correlation: if concept
   ``A`` is generally easier than ``B`` and learners who struggle with ``A``
   also struggle with ``B``, we add edge ``A -> B``.

All artefacts are written into ``data/graph/`` and ``data/processed/`` so that
later phases (GNN, RL, API) can load them without re-reading the raw interaction
parquet.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


_CONCEPT_STATS_COLUMNS = [
    "concept_id",
    "skill_id",
    "skill_name",
    "n_attempts",
    "n_users",
    "mean_correct",
    "mean_rt",
    "difficulty",
    "initial_stability",
]


@dataclass(frozen=True)
class GraphBuildResult:
    n_nodes: int
    n_prereq_edges: int
    n_cooccurrence_edges: int
    cooc_threshold: float


# ---------------------------------------------------------------------------
# concept statistics
# ---------------------------------------------------------------------------


def compute_concept_stats(
    interactions: pd.DataFrame,
    vocab: Dict[str, Any],
    max_stability_days: float = 30.0,
) -> pd.DataFrame:
    """Aggregate per-concept stats from the cleaned ASSISTments parquet.

    ``vocab`` is the dict emitted by ``prism.data.vocab.build_concept_vocab``.
    Concepts missing from the interactions frame are still included with
    ``n_attempts=0`` so that downstream tensors index cleanly.
    """
    assist_map: Dict[str, int] = vocab.get("assistments", {})
    if not assist_map:
        raise ValueError("vocab.assistments is empty — cannot compute concept stats.")

    # Map skill_id (as stringified key used in vocab) -> concept_id.
    # interactions['skill_id'] may be float or string; key into vocab by str(skill).
    df = interactions.copy()
    df["skill_key"] = df["skill_id"].astype(str)
    df["concept_id"] = df["skill_key"].map(assist_map)
    df = df.dropna(subset=["concept_id"])
    df["concept_id"] = df["concept_id"].astype(int)

    skill_name_col = "skill_name" if "skill_name" in df.columns else None

    if skill_name_col is not None:
        first_name = (
            df.groupby("concept_id")[skill_name_col].agg(
                lambda s: str(s.dropna().iloc[0]) if s.dropna().size else ""
            )
        )
    else:
        first_name = pd.Series(dtype=str)

    agg = (
        df.groupby("concept_id")
        .agg(
            skill_id=("skill_id", "first"),
            n_attempts=("correct", "size"),
            n_users=("user_id", "nunique"),
            mean_correct=("correct", "mean"),
            mean_rt=("response_time_s", "mean"),
        )
        .reset_index()
    )
    agg["skill_id"] = agg["skill_id"].astype(str)
    agg["skill_name"] = agg["concept_id"].map(first_name).fillna(
        agg["skill_id"].apply(lambda s: f"Skill {s}")
    )

    # Fill concepts that appear in vocab but not in data (defensive).
    all_concepts = sorted({int(v) for v in assist_map.values()})
    missing = [cid for cid in all_concepts if cid not in set(agg["concept_id"])]
    if missing:
        fill = pd.DataFrame(
            {
                "concept_id": missing,
                "skill_id": ["?" for _ in missing],
                "skill_name": [f"Concept {cid}" for cid in missing],
                "n_attempts": [0 for _ in missing],
                "n_users": [0 for _ in missing],
                "mean_correct": [0.5 for _ in missing],
                "mean_rt": [np.nan for _ in missing],
            }
        )
        agg = pd.concat([agg, fill], ignore_index=True)

    agg = agg.sort_values("concept_id").reset_index(drop=True)
    agg["difficulty"] = (1.0 - agg["mean_correct"].clip(0.0, 1.0)).clip(0.05, 0.95)
    agg["initial_stability"] = (
        max_stability_days * (1.0 - agg["difficulty"])
    ).clip(1.0, max_stability_days)

    return agg[_CONCEPT_STATS_COLUMNS]


# ---------------------------------------------------------------------------
# co-occurrence & prerequisite inference
# ---------------------------------------------------------------------------


def _compute_cooccurrence(
    interactions: pd.DataFrame,
    min_sessions: int = 2,
    min_fraction: float = 0.005,
) -> Tuple[List[Tuple[int, int, float]], float, int]:
    """Return ``[(a, b, weight), ...]`` with ``a < b`` and total session count."""
    sess = interactions.groupby(["user_id", "session_id"])["concept_id"].unique()
    n_sessions = int(len(sess))
    threshold_count = max(min_sessions, int(n_sessions * min_fraction))

    counts: Dict[Tuple[int, int], int] = {}
    for concepts in sess:
        uniq = np.unique(concepts)
        if len(uniq) < 2:
            continue
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = int(uniq[i]), int(uniq[j])
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                counts[key] = counts.get(key, 0) + 1

    edges = [
        (a, b, cnt / max(1, n_sessions))
        for (a, b), cnt in counts.items()
        if cnt >= threshold_count
    ]
    return edges, float(threshold_count), n_sessions


def _infer_prerequisites(
    interactions: pd.DataFrame,
    cooc_edges: List[Tuple[int, int, float]],
    min_users_both: int = 10,
    corr_threshold: float = 0.15,
    low_accuracy_threshold: float = 0.5,
    directional_gap: float = 0.05,
) -> List[Tuple[int, int, float]]:
    """Decide edge direction via user-level accuracy correlation."""
    if not cooc_edges:
        return []

    user_concept_acc = (
        interactions.groupby(["user_id", "concept_id"])["correct"]
        .mean()
        .unstack(fill_value=np.nan)
    )

    prereqs: List[Tuple[int, int, float]] = []
    for a, b, _ in cooc_edges:
        if a not in user_concept_acc.columns or b not in user_concept_acc.columns:
            continue
        both = user_concept_acc[[a, b]].dropna()
        if len(both) < min_users_both:
            continue
        corr = both[a].corr(both[b])
        if pd.isna(corr) or corr < corr_threshold:
            continue

        acc_a = float(both[a].mean())
        acc_b = float(both[b].mean())

        low_a_mask = both[a] < low_accuracy_threshold
        if low_a_mask.sum() > 3:
            b_when_a_low = float(both.loc[low_a_mask, b].mean())
            b_otherwise = float(both.loc[~low_a_mask, b].mean())
            if acc_a > acc_b and b_when_a_low < b_otherwise - directional_gap:
                prereqs.append((int(a), int(b), float(corr)))
                continue

        # Symmetric check from B's side.
        low_b_mask = both[b] < low_accuracy_threshold
        if low_b_mask.sum() > 3 and acc_b > acc_a:
            a_when_b_low = float(both.loc[low_b_mask, a].mean())
            a_otherwise = float(both.loc[~low_b_mask, a].mean())
            if a_when_b_low < a_otherwise - directional_gap:
                prereqs.append((int(b), int(a), float(corr)))

    return prereqs


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def build_knowledge_graph(
    data_dir: str | Path = "data",
    max_interactions: Optional[int] = None,
    max_users: Optional[int] = None,
    min_sessions_for_cooc: int = 2,
    min_cooc_fraction: float = 0.005,
) -> GraphBuildResult:
    """Build concept_stats, the graph artefacts, and graph_data.json.

    Artefacts written:

    * ``data/processed/concept_stats.parquet``
    * ``data/graph/knowledge_graph.gpickle``
    * ``data/graph/pyg_graph.pt`` (only if ``torch`` + ``torch_geometric`` importable)
    * ``data/graph/graph_meta.json``
    * ``data/processed/graph_data.json`` (for the frontend)
    """
    data_dir = Path(data_dir)
    proc = data_dir / "processed"
    graph_dir = data_dir / "graph"
    proc.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = proc / "concept_vocab.json"
    interactions_path = proc / "assistments_clean.parquet"
    if not vocab_path.exists() or not interactions_path.exists():
        raise FileNotFoundError(
            "Pipeline outputs missing. Run `python scripts/run_pipeline.py` first "
            "so that concept_vocab.json and assistments_clean.parquet exist."
        )

    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)

    interactions = pd.read_parquet(interactions_path)
    if max_interactions is not None and len(interactions) > max_interactions:
        interactions = interactions.sample(n=max_interactions, random_state=42).reset_index(drop=True)
    if max_users is not None:
        unique_users = interactions["user_id"].unique()
        if len(unique_users) > max_users:
            rng = np.random.RandomState(42)
            keep = rng.choice(unique_users, size=max_users, replace=False)
            interactions = interactions[interactions["user_id"].isin(keep)].copy()

    concept_stats = compute_concept_stats(interactions, vocab)
    concept_stats.to_parquet(proc / "concept_stats.parquet", index=False)

    # Map skill_id -> concept_id on interactions so downstream joins cleanly.
    assist_map: Dict[str, int] = vocab.get("assistments", {})
    df = interactions.copy()
    df["concept_id"] = df["skill_id"].astype(str).map(assist_map)
    df = df.dropna(subset=["concept_id"])
    df["concept_id"] = df["concept_id"].astype(int)

    cooc_edges, cooc_threshold, n_sessions = _compute_cooccurrence(
        df, min_sessions=min_sessions_for_cooc, min_fraction=min_cooc_fraction
    )
    prereq_edges = _infer_prerequisites(df, cooc_edges)

    # Build NetworkX digraph and optionally PyG data.
    import networkx as nx

    graph = nx.DiGraph()
    for _, row in concept_stats.iterrows():
        graph.add_node(
            int(row["concept_id"]),
            name=str(row["skill_name"]),
            difficulty=float(row["difficulty"]),
            initial_stability=float(row["initial_stability"]),
            n_attempts=int(row["n_attempts"]),
            n_users=int(row["n_users"]),
        )
    for src, dst, w in prereq_edges:
        graph.add_edge(int(src), int(dst), weight=float(w), type="prerequisite")

    # Persist NetworkX via pickle (gpickle was deprecated in networkx 3.x).
    with open(graph_dir / "knowledge_graph.gpickle", "wb") as f:
        pickle.dump(graph, f)

    concept_ids: List[int] = sorted(graph.nodes())
    id_to_idx = {cid: i for i, cid in enumerate(concept_ids)}

    pyg_saved = _save_pyg_graph(graph, concept_ids, id_to_idx, graph_dir)

    meta = {
        "concept_ids": concept_ids,
        "id_to_idx": id_to_idx,
        "n_nodes": int(graph.number_of_nodes()),
        "n_edges": int(graph.number_of_edges()),
        "n_cooccurrence_edges": int(len(cooc_edges)),
        "cooc_threshold": float(cooc_threshold),
        "n_sessions_total": int(n_sessions),
        "pyg_saved": pyg_saved,
    }
    with open(graph_dir / "graph_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Export graph_data.json for the frontend.
    graph_json = {
        "nodes": [
            {
                "id": int(cid),
                "label": graph.nodes[cid].get("name", f"Concept {cid}"),
                "difficulty": float(graph.nodes[cid].get("difficulty", 0.5)),
                "initial_stability": float(graph.nodes[cid].get("initial_stability", 5.0)),
                "n_attempts": int(graph.nodes[cid].get("n_attempts", 0)),
            }
            for cid in concept_ids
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
    with open(proc / "graph_data.json", "w", encoding="utf-8") as f:
        json.dump(graph_json, f)

    return GraphBuildResult(
        n_nodes=int(graph.number_of_nodes()),
        n_prereq_edges=int(graph.number_of_edges()),
        n_cooccurrence_edges=int(len(cooc_edges)),
        cooc_threshold=float(cooc_threshold),
    )


def _save_pyg_graph(
    graph: "Any",
    concept_ids: List[int],
    id_to_idx: Dict[int, int],
    graph_dir: Path,
) -> bool:
    """Save a ``torch_geometric.data.Data`` artefact. Returns False if torch/PyG are unavailable."""
    try:
        import torch
        from torch_geometric.data import Data
    except Exception:
        return False

    max_degree = max((graph.degree(cid) for cid in concept_ids), default=1) or 1

    x_rows: List[List[float]] = []
    for cid in concept_ids:
        attrs = graph.nodes[cid]
        d = float(attrs.get("difficulty", 0.5))
        s_norm = float(attrs.get("initial_stability", 5.0)) / 30.0
        deg_norm = float(graph.degree(cid)) / float(max_degree)
        x_rows.append([d, s_norm, deg_norm])

    x = torch.tensor(x_rows, dtype=torch.float)

    edges = [(id_to_idx[u], id_to_idx[v]) for u, v in graph.edges()]
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(
            [[float(graph[u][v].get("weight", 1.0))] for u, v in graph.edges()],
            dtype=torch.float,
        )
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 1), dtype=torch.float)

    pyg_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(concept_ids))
    torch.save(pyg_data, graph_dir / "pyg_graph.pt")
    torch.save(
        {"id_to_idx": id_to_idx, "concept_ids": concept_ids},
        graph_dir / "graph_meta.pt",
    )
    return True
