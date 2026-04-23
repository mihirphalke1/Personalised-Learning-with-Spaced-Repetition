"""
Pydantic models for all API request/response types.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ── Word models ──────────────────────────────────────────

class WordOut(BaseModel):
    id: str
    word: str
    phonetic: Optional[str] = None
    part_of_speech: Optional[str] = None
    definitions: list[str] = []
    example_sentence: Optional[str] = None
    cluster: Optional[str] = None
    difficulty: float = 0.5
    frequency: int = 3


class WordStateOut(BaseModel):
    word_id: str
    stability: float = 0.0
    difficulty: float = 0.5
    efactor: float = 2.5
    interval_days: float = 0.0
    repetitions: int = 0
    lapses: int = 0
    last_reviewed: Optional[str] = None
    next_review: Optional[str] = None
    forgetting_probability: float = 1.0
    deck: str = "to_learn"  # to_learn | learning | mastered | forgotten


class WordWithState(BaseModel):
    """Word data combined with user's memory state."""
    word: WordOut
    state: WordStateOut
    synonyms: list[str] = []
    antonyms: list[str] = []


# ── Study session models ─────────────────────────────────

class ReviewRequest(BaseModel):
    word_id: str
    response: str = Field(..., pattern="^(know|forgot|skip)$")
    response_time_ms: int = 0
    session_id: Optional[str] = None


class ReviewResponse(BaseModel):
    word_id: str
    response: str
    xp_earned: int = 0
    new_state: WordStateOut
    streak_updated: bool = False
    level_up: bool = False
    message: Optional[str] = None


class StudySession(BaseModel):
    session_id: str
    words: list[WordWithState]
    total_count: int
    new_count: int
    review_count: int


class SessionSummary(BaseModel):
    session_id: str
    words_reviewed: int
    words_correct: int
    words_forgot: int
    words_skipped: int
    accuracy: float
    xp_earned: int
    duration_seconds: Optional[int] = None
    streak: int
    level: int
    total_xp: int


# ── Dashboard / Stats models ────────────────────────────

class DashboardStats(BaseModel):
    total_words: int
    words_due: int
    words_mastered: int
    words_learning: int
    words_forgotten: int
    words_new: int
    total_xp: int
    level: int
    level_progress: float  # 0-1 progress to next level
    current_streak: int
    longest_streak: int
    today_reviews: int
    daily_goal: int
    accuracy_7d: float
    retention_avg: float


class DeckSummary(BaseModel):
    name: str
    display_name: str
    count: int
    avg_retention: float
    words: list[WordWithState] = []


class DeckListOut(BaseModel):
    decks: list[DeckSummary]


# ── Progress models ──────────────────────────────────────

class DailyProgress(BaseModel):
    date: str
    reviews: int
    correct: int
    forgot: int
    skipped: int
    xp: int


class ClusterMastery(BaseModel):
    cluster: str
    avg_retention: float
    word_count: int
    mastered_count: int


class ProgressData(BaseModel):
    weekly: list[DailyProgress]
    clusters: list[ClusterMastery]
    retention_distribution: list[dict]  # [{range: "0-20", count: 5}, ...]
    total_study_days: int


# ── Knowledge graph models ───────────────────────────────

class GraphNode(BaseModel):
    id: str
    word: str
    cluster: str
    mastery: Optional[float] = None
    difficulty: float = 0.5
    stability: float = 0.0
    meaning: Optional[str] = None
    phonetic: Optional[str] = None


class GraphEdge(BaseModel):
    source: str
    target: str
    weight: float = 0.8
    relation: str = "synonym"


class GraphData(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    clusters: list[str]


# ── Settings models ──────────────────────────────────────

class SettingsOut(BaseModel):
    daily_goal: int = 20
    new_words_per_session: int = 5
    session_size: int = 20
    reminders_enabled: bool = False
    reminder_time: Optional[str] = None


class SettingsUpdate(BaseModel):
    daily_goal: Optional[int] = None
    new_words_per_session: Optional[int] = None
    session_size: Optional[int] = None
    reminders_enabled: Optional[bool] = None
    reminder_time: Optional[str] = None


class ExportData(BaseModel):
    user_stats: dict
    word_states: list[dict]
    review_history: list[dict]
    sessions: list[dict]
