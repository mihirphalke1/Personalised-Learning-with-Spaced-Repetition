"""
Scheduling engine for GRE vocabulary study sessions.
Determines which words to review and in what order.
"""

from datetime import datetime, timezone
from backend.database import get_db
from backend.engine.memory import forgetting_probability, days_since


def get_due_words(user_id: str = "default") -> list[dict]:
    """Get all words that are due for review (next_review <= now)."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        rows = conn.execute("""
            SELECT ws.*, w.word, w.cluster, w.frequency
            FROM word_states ws
            JOIN words w ON w.id = ws.word_id
            WHERE ws.user_id = ?
              AND ws.next_review IS NOT NULL
              AND ws.next_review <= ?
              AND ws.repetitions > 0
            ORDER BY ws.next_review ASC
        """, (user_id, now)).fetchall()
    return [dict(r) for r in rows]


def get_new_words(user_id: str = "default", limit: int = 5) -> list[dict]:
    """Get words the user hasn't seen yet, ordered by frequency."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT w.*
            FROM words w
            LEFT JOIN word_states ws ON ws.word_id = w.id AND ws.user_id = ?
            WHERE ws.word_id IS NULL
               OR (ws.repetitions = 0 AND ws.last_reviewed IS NULL)
            ORDER BY w.frequency DESC, RANDOM()
            LIMIT ?
        """, (user_id, limit)).fetchall()
    return [dict(r) for r in rows]


def get_reinforcement_words(failed_word_id: str, user_id: str = "default", limit: int = 3) -> list[dict]:
    """Get synonym neighbors of a failed word for reinforcement."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT w.*, ws.stability, ws.repetitions, ws.lapses
            FROM word_edges e
            JOIN words w ON (w.id = e.target_id OR w.id = e.source_id)
            LEFT JOIN word_states ws ON ws.word_id = w.id AND ws.user_id = ?
            WHERE (e.source_id = ? OR e.target_id = ?)
              AND w.id != ?
            ORDER BY e.weight DESC
            LIMIT ?
        """, (user_id, failed_word_id, failed_word_id, failed_word_id, limit)).fetchall()
    return [dict(r) for r in rows]


def build_session(user_id: str = "default", session_size: int = 20, max_new: int = 5) -> list[dict]:
    """
    Build a study session with prioritized word selection.

    Priority order:
    1. Overdue words (sorted by forgetting probability, highest first)
    2. New words (capped at max_new)
    3. Interleaved from different clusters for variety
    """
    session = []
    seen_ids = set()

    # 1. Due words — sorted by urgency
    due = get_due_words(user_id)
    for w in due:
        if len(session) >= session_size:
            break
        elapsed = days_since(w.get("last_reviewed"))
        stab = w.get("stability", 1.0)
        w["_priority"] = forgetting_probability(stab, elapsed)
        w["_type"] = "review"
        session.append(w)
        seen_ids.add(w["word_id"])

    # Sort due words by priority (highest forgetting prob first)
    review_count = len(session)
    session.sort(key=lambda x: x.get("_priority", 0), reverse=True)

    # 2. New words
    remaining = session_size - len(session)
    if remaining > 0:
        new_limit = min(max_new, remaining)
        new_words = get_new_words(user_id, new_limit)
        for w in new_words:
            if w["id"] not in seen_ids:
                w["_type"] = "new"
                w["_priority"] = 0
                session.append(w)
                seen_ids.add(w["id"])

    # 3. Interleave — alternate clusters where possible
    clusters_seen = {}
    interleaved = []
    remaining_items = list(session)

    while remaining_items:
        # Find item from least-seen cluster
        best = None
        best_count = float("inf")
        for item in remaining_items:
            c = item.get("cluster", "")
            count = clusters_seen.get(c, 0)
            if count < best_count:
                best_count = count
                best = item
        if best:
            remaining_items.remove(best)
            c = best.get("cluster", "")
            clusters_seen[c] = clusters_seen.get(c, 0) + 1
            interleaved.append(best)

    new_count = len(session) - review_count
    return {
        "words": interleaved,
        "total_count": len(interleaved),
        "review_count": review_count,
        "new_count": new_count,
    }


def get_due_count(user_id: str = "default") -> int:
    """Count words currently due for review."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        row = conn.execute("""
            SELECT COUNT(*) as c FROM word_states
            WHERE user_id = ?
              AND next_review IS NOT NULL
              AND next_review <= ?
              AND repetitions > 0
        """, (user_id, now)).fetchone()
    return row["c"] if row else 0
