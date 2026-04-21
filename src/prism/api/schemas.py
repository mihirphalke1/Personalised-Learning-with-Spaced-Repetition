"""Pydantic v2 request / response models for the PRISM API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# learner
# ---------------------------------------------------------------------------


class LearnerProfileIn(BaseModel):
    learner_id: str = Field(..., min_length=1, max_length=64)
    base_ability: float = Field(0.7, ge=0.0, le=1.0)
    learning_rate: float = Field(1.0, ge=0.1, le=3.0)
    fatigue_rate: float = Field(1.0, ge=0.1, le=3.0)
    goal_concepts: Optional[List[int]] = None


class LearnerProfile(LearnerProfileIn):
    session_count: int = 0
    total_reviews: int = 0


# ---------------------------------------------------------------------------
# session
# ---------------------------------------------------------------------------


class SessionStartIn(BaseModel):
    learner_id: str
    max_steps: int = Field(20, ge=1, le=100)
    goal_concepts: Optional[List[int]] = None


class SessionAction(BaseModel):
    action_type: str
    concept_id: int
    concept_label: Optional[str] = None
    recommended_review_time: Optional[float] = None


class SessionStepIn(BaseModel):
    session_id: str
    correct: bool
    response_time_s: float = Field(5.0, ge=0.0, le=600.0)


class SessionResult(BaseModel):
    session_id: str
    learner_id: str
    step: int
    max_steps: int
    done: bool
    last_action: Optional[SessionAction] = None
    next_action: Optional[SessionAction] = None
    reward: float = 0.0
    info: Dict[str, float] = Field(default_factory=dict)


class SessionStatus(BaseModel):
    session_id: str
    learner_id: str
    step: int
    max_steps: int
    done: bool
    total_reward: float
    recent_concepts: List[int]


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------


class GraphNode(BaseModel):
    id: int
    label: str
    difficulty: float
    initial_stability: float
    n_attempts: int = 0
    p_recall: Optional[float] = None


class GraphEdge(BaseModel):
    source: int
    target: int
    weight: float


class GraphData(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]


class GraphStats(BaseModel):
    n_nodes: int
    n_edges: int
    avg_difficulty: float
    avg_stability: float


# ---------------------------------------------------------------------------
# analytics
# ---------------------------------------------------------------------------


class ConceptStateOut(BaseModel):
    concept_id: int
    label: Optional[str] = None
    stability: float
    p_recall: float
    n_reviews: int
    n_correct: int


class AnalyticsSummary(BaseModel):
    learner_id: str
    total_reviews: int
    mastered: int
    at_risk: int
    overall_recall: float
    by_concept: List[ConceptStateOut]


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    version: str
    policy_loaded: bool
    graph_loaded: bool
    n_concepts: int
