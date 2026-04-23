"""
Memory model for GRE vocabulary learning.
Implements SM-2 algorithm with Ebbinghaus forgetting curve.
"""

import math
from datetime import datetime, timedelta, timezone


def forgetting_probability(stability: float, elapsed_days: float) -> float:
    """P(forget) = 1 - e^(-t/S). Returns value between 0 and 1."""
    if stability <= 0:
        return 1.0
    return 1.0 - math.exp(-elapsed_days / max(stability, 0.1))


def retrievability(stability: float, elapsed_days: float) -> float:
    """P(recall) = e^(-t/S). Returns value between 0 and 1."""
    if stability <= 0:
        return 0.0
    return math.exp(-elapsed_days / max(stability, 0.1))


def days_since(iso_timestamp: str | None) -> float:
    """Calculate days elapsed since the given ISO timestamp."""
    if not iso_timestamp:
        return 999.0
    try:
        then = datetime.fromisoformat(iso_timestamp)
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        return max(0.0, (now - then).total_seconds() / 86400.0)
    except (ValueError, TypeError):
        return 999.0


def compute_next_review(interval_days: float) -> str:
    """Compute the next review ISO timestamp from now + interval."""
    dt = datetime.now(timezone.utc) + timedelta(days=interval_days)
    return dt.isoformat()


def update_on_know(state: dict) -> dict:
    """
    User pressed 'I Know'. Increase interval and stability.
    SM-2: interval = prev_interval * efactor
    """
    s = state.copy()
    reps = s.get("repetitions", 0)
    ef = s.get("efactor", 2.5)
    stab = s.get("stability", 1.0)

    # SM-2 efactor update
    ef = max(1.3, ef + 0.1)

    if reps == 0:
        interval = 1.0
    elif reps == 1:
        interval = 3.0
    else:
        prev = s.get("interval_days", 1.0)
        interval = prev * ef

    # Cap interval at 180 days
    interval = min(interval, 180.0)

    # Stability grows
    stab = max(1.0, stab * 1.4 + 0.5)

    now = datetime.now(timezone.utc).isoformat()
    s.update({
        "efactor": round(ef, 3),
        "interval_days": round(interval, 2),
        "repetitions": reps + 1,
        "stability": round(stab, 2),
        "last_reviewed": now,
        "next_review": compute_next_review(interval),
    })
    return s


def update_on_forgot(state: dict) -> dict:
    """
    User pressed 'I Forgot'. Reset interval, increase difficulty.
    """
    s = state.copy()
    ef = s.get("efactor", 2.5)
    lapses = s.get("lapses", 0)
    diff = s.get("difficulty", 0.5)
    stab = s.get("stability", 1.0)

    ef = max(1.3, ef - 0.2)
    diff = min(1.0, diff + 0.05)
    stab = max(0.5, stab * 0.4)

    now = datetime.now(timezone.utc).isoformat()
    s.update({
        "efactor": round(ef, 3),
        "interval_days": 0.5,  # Review again in 12 hours
        "repetitions": 0,
        "lapses": lapses + 1,
        "difficulty": round(diff, 3),
        "stability": round(stab, 2),
        "last_reviewed": now,
        "next_review": compute_next_review(0.5),
    })
    return s


def update_on_skip(state: dict) -> dict:
    """User pressed 'Skip'. Minor stability decay, no interval change."""
    s = state.copy()
    stab = s.get("stability", 1.0)
    stab = max(0.5, stab * 0.95)
    s["stability"] = round(stab, 2)
    return s


def classify_deck(state: dict) -> str:
    """Classify a word into a deck based on its memory state."""
    reps = state.get("repetitions", 0)
    lapses = state.get("lapses", 0)
    stab = state.get("stability", 0)
    last = state.get("last_reviewed")

    if reps == 0 and last is None:
        return "to_learn"
    if lapses >= 3 or (stab < 2.0 and reps > 0):
        return "forgotten"
    if stab >= 15.0 and reps >= 3:
        return "mastered"
    return "learning"


def calculate_xp(response: str, reps: int) -> int:
    """Calculate XP earned from a review response."""
    if response == "know":
        return 15 if reps == 0 else 10
    if response == "forgot":
        return 2  # Small XP for effort
    return 0  # Skip


XP_LEVELS = [0, 100, 300, 600, 1000, 1600, 2400, 3500, 5000, 7000, 10000]
LEVEL_NAMES = [
    "Novice", "Apprentice", "Scholar", "Adept", "Expert",
    "Sage", "Master", "Grandmaster", "Virtuoso", "Polyglot", "Legendary"
]


def level_from_xp(xp: int) -> tuple[int, float]:
    """Returns (level, progress_to_next) from total XP."""
    for i in range(len(XP_LEVELS) - 1):
        if xp < XP_LEVELS[i + 1]:
            progress = (xp - XP_LEVELS[i]) / (XP_LEVELS[i + 1] - XP_LEVELS[i])
            return i + 1, round(progress, 3)
    return len(XP_LEVELS), 1.0
