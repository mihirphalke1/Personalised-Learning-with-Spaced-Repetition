from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prism.api.main import create_app
from prism.api.state import PRISMState, set_state


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    (data_dir / "graph").mkdir(parents=True)

    # Minimal graph_data.json so /graph and /health reflect real wiring.
    graph_data = {
        "nodes": [
            {"id": 0, "label": "Concept 0", "difficulty": 0.3, "initial_stability": 7.0, "n_attempts": 10},
            {"id": 1, "label": "Concept 1", "difficulty": 0.7, "initial_stability": 4.0, "n_attempts": 5},
            {"id": 2, "label": "Concept 2", "difficulty": 0.5, "initial_stability": 5.0, "n_attempts": 8},
        ],
        "edges": [{"source": 0, "target": 1, "weight": 0.4}],
    }
    with open(data_dir / "processed" / "graph_data.json", "w") as f:
        json.dump(graph_data, f)

    # Give the state a fresh, isolated root so tests don't clobber each other.
    set_state(PRISMState(data_dir=data_dir, checkpoints_dir=tmp_path / "checkpoints"))
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health_returns_ok(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["graph_loaded"] is True
    assert body["policy_loaded"] is False
    assert body["n_concepts"] >= 3


def test_create_and_get_learner(client: TestClient):
    r = client.post(
        "/learner",
        json={"learner_id": "alice", "base_ability": 0.8, "learning_rate": 1.0, "fatigue_rate": 1.0},
    )
    assert r.status_code == 201
    data = r.json()
    assert data["learner_id"] == "alice"
    assert data["base_ability"] == pytest.approx(0.8)

    r2 = client.get("/learner/alice")
    assert r2.status_code == 200
    assert r2.json()["learner_id"] == "alice"


def test_create_learner_rejects_duplicate(client: TestClient):
    client.post("/learner", json={"learner_id": "bob"})
    r = client.post("/learner", json={"learner_id": "bob"})
    assert r.status_code == 409


def test_list_learners(client: TestClient):
    client.post("/learner", json={"learner_id": "a"})
    client.post("/learner", json={"learner_id": "b"})
    r = client.get("/learner")
    assert r.status_code == 200
    ids = [x["learner_id"] for x in r.json()]
    assert {"a", "b"}.issubset(ids)


def test_graph_endpoint(client: TestClient):
    r = client.get("/graph")
    assert r.status_code == 200
    data = r.json()
    assert len(data["nodes"]) == 3
    assert len(data["edges"]) == 1
    assert data["nodes"][0]["label"].startswith("Concept")


def test_graph_stats(client: TestClient):
    r = client.get("/graph/stats")
    assert r.status_code == 200
    s = r.json()
    assert s["n_nodes"] == 3
    assert s["n_edges"] == 1
    assert 0.0 <= s["avg_difficulty"] <= 1.0


def test_session_start_and_step(client: TestClient):
    client.post("/learner", json={"learner_id": "carol", "base_ability": 0.8})
    r = client.post("/session/start", json={"learner_id": "carol", "max_steps": 3})
    assert r.status_code == 201
    body = r.json()
    session_id = body["session_id"]
    assert body["step"] == 0
    assert body["done"] is False
    assert body["next_action"] is not None
    assert body["next_action"]["action_type"] in (
        "review", "introduce", "reinforce_prereq", "interleave", "defer", "end_session",
    )

    # Step three times to complete the max_steps=3 session.
    for i in range(3):
        r = client.post(
            "/session/step",
            json={"session_id": session_id, "correct": bool(i % 2), "response_time_s": 5.0},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["step"] == i + 1
    assert body["done"] is True

    r_status = client.get(f"/session/{session_id}/status")
    assert r_status.status_code == 200
    assert r_status.json()["done"] is True


def test_session_start_auto_registers_unknown_learner(client: TestClient):
    r = client.post("/session/start", json={"learner_id": "anon_1", "max_steps": 2})
    assert r.status_code == 201
    assert r.json()["learner_id"] == "anon_1"


def test_session_step_rejects_unknown_session(client: TestClient):
    r = client.post(
        "/session/step",
        json={"session_id": "does-not-exist", "correct": True, "response_time_s": 3.0},
    )
    assert r.status_code == 404


def test_session_step_after_done_409(client: TestClient):
    r = client.post("/session/start", json={"learner_id": "dan", "max_steps": 1})
    sid = r.json()["session_id"]
    client.post("/session/step", json={"session_id": sid, "correct": True, "response_time_s": 4.0})
    r = client.post("/session/step", json={"session_id": sid, "correct": True, "response_time_s": 4.0})
    assert r.status_code == 409


def test_analytics_endpoint_after_session(client: TestClient):
    client.post("/learner", json={"learner_id": "eve"})
    r = client.post("/session/start", json={"learner_id": "eve", "max_steps": 3})
    sid = r.json()["session_id"]
    for i in range(3):
        client.post("/session/step", json={"session_id": sid, "correct": True, "response_time_s": 5.0})

    r = client.get("/analytics/eve")
    assert r.status_code == 200
    body = r.json()
    assert body["learner_id"] == "eve"
    assert body["total_reviews"] >= 0
    assert 0.0 <= body["overall_recall"] <= 1.0
    assert isinstance(body["by_concept"], list)


def test_analytics_unknown_learner_404(client: TestClient):
    r = client.get("/analytics/nobody_here")
    assert r.status_code == 404
