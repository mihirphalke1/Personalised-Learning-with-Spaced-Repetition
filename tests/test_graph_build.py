from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _synthetic_interactions(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Skills 10, 20, 30 form a chain: 10 is easiest, 30 is hardest.
    # Learners who struggle with 10 tend to fail on 20; same for 20->30.
    rows = []
    order = 1
    skill_difficulties = {10: 0.15, 20: 0.40, 30: 0.70}
    for uid in range(80):
        ability = rng.uniform(0.2, 0.9)
        session_id = 0
        for cycle in range(3):
            # Each session touches multiple skills to create co-occurrence.
            for skill, diff in skill_difficulties.items():
                for _ in range(rng.integers(2, 4)):
                    p = float(np.clip(ability * (1 - diff) + 0.1, 0.05, 0.95))
                    correct = float(rng.random() < p)
                    rows.append(
                        {
                            "order_id": order,
                            "user_id": f"u{uid}",
                            "skill_id": float(skill),
                            "skill_name": f"Skill_{skill}",
                            "problem_id": f"p{order}",
                            "correct": correct,
                            "response_time_s": 5.0,
                            "attempt_count": 1,
                            "hint_count": 0.0,
                            "overlap_time": 1.0,
                            "session_id": session_id,
                            "session_position": 1,
                            "session_elapsed_s": 0.0,
                            "rolling_accuracy_5": 0.5,
                            "fatigue_proxy": 0.0,
                        }
                    )
                    order += 1
            session_id += 1
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path
    proc = data_dir / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    df = _synthetic_interactions()
    df.to_parquet(proc / "assistments_clean.parquet", index=False)

    skill_ids = sorted({str(s) for s in df["skill_id"].unique()})
    vocab = {
        "assistments": {sid: i for i, sid in enumerate(skill_ids)},
        "duolingo": {},
    }
    with open(proc / "concept_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f)
    return data_dir


def test_concept_stats_populated_for_every_vocab_concept(synthetic_data_dir: Path):
    from prism.graph.build import compute_concept_stats

    df = pd.read_parquet(synthetic_data_dir / "processed" / "assistments_clean.parquet")
    vocab = json.loads((synthetic_data_dir / "processed" / "concept_vocab.json").read_text())
    stats = compute_concept_stats(df, vocab)
    assert set(stats["concept_id"]) == {0, 1, 2}
    assert (stats["n_attempts"] > 0).all()
    assert (stats["difficulty"] > 0).all()
    assert (stats["difficulty"] < 1).all()
    # Harder concepts should get lower initial stability.
    harder = stats.loc[stats["difficulty"].idxmax(), "initial_stability"]
    easier = stats.loc[stats["difficulty"].idxmin(), "initial_stability"]
    assert harder <= easier


def test_build_knowledge_graph_writes_artefacts(synthetic_data_dir: Path):
    from prism.graph.build import build_knowledge_graph

    result = build_knowledge_graph(
        data_dir=synthetic_data_dir,
        min_sessions_for_cooc=2,
        min_cooc_fraction=0.001,
    )

    proc = synthetic_data_dir / "processed"
    graph_dir = synthetic_data_dir / "graph"
    assert (proc / "concept_stats.parquet").exists()
    assert (graph_dir / "knowledge_graph.gpickle").exists()
    assert (graph_dir / "graph_meta.json").exists()
    assert (proc / "graph_data.json").exists()

    with open(graph_dir / "knowledge_graph.gpickle", "rb") as f:
        graph = pickle.load(f)
    assert graph.number_of_nodes() == 3
    assert result.n_nodes == 3
    # Graph could have zero prereq edges depending on RNG, but co-occurrence
    # must be positive given that the same session touches all three skills.
    assert result.n_cooccurrence_edges >= 1

    with open(proc / "graph_data.json") as f:
        data = json.load(f)
    assert len(data["nodes"]) == 3
    assert all("label" in n for n in data["nodes"])
    assert all(0.0 <= n["difficulty"] <= 1.0 for n in data["nodes"])
