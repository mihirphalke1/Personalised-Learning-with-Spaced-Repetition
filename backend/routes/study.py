"""
Study session API routes.
Handles session creation, review submission, and session summary.
"""

import uuid
from datetime import datetime, timezone
from fastapi import APIRouter

from backend.database import get_db
from backend.models import (
    ReviewRequest, ReviewResponse, StudySession,
    WordWithState, WordOut, WordStateOut, SessionSummary,
)
from backend.engine.memory import (
    update_on_know, update_on_forgot, update_on_skip,
    calculate_xp, level_from_xp, forgetting_probability,
    days_since, classify_deck,
)
from backend.engine.scheduler import build_session

router = APIRouter(prefix="/api/study", tags=["study"])


def _get_word_with_state(conn, word_id: str, user_id: str = "default") -> WordWithState | None:
    w = conn.execute("SELECT * FROM words WHERE id = ?", (word_id,)).fetchone()
    if not w:
        return None
    w = dict(w)

    s = conn.execute(
        "SELECT * FROM word_states WHERE user_id = ? AND word_id = ?",
        (user_id, word_id)
    ).fetchone()
    s = dict(s) if s else {}

    elapsed = days_since(s.get("last_reviewed"))
    stab = s.get("stability", 0)
    fp = forgetting_probability(stab, elapsed) if stab > 0 else 1.0

    edges = conn.execute("""
        SELECT target_id, source_id, relation FROM word_edges
        WHERE source_id = ? OR target_id = ?
    """, (word_id, word_id)).fetchall()

    synonyms = []
    antonyms = []
    for e in edges:
        other = e["target_id"] if e["source_id"] == word_id else e["source_id"]
        if e["relation"] == "antonym":
            antonyms.append(other)
        else:
            synonyms.append(other)

    import json
    defs = []
    try:
        defs = json.loads(w.get("definitions", "[]"))
    except (json.JSONDecodeError, TypeError):
        defs = [w.get("definitions", "")] if w.get("definitions") else []

    return WordWithState(
        word=WordOut(
            id=w["id"], word=w["word"], phonetic=w.get("phonetic"),
            part_of_speech=w.get("part_of_speech"), definitions=defs,
            example_sentence=w.get("example_sentence"), cluster=w.get("cluster"),
            difficulty=w.get("difficulty", 0.5), frequency=w.get("frequency", 3),
        ),
        state=WordStateOut(
            word_id=word_id,
            stability=s.get("stability", 0), difficulty=s.get("difficulty", 0.5),
            efactor=s.get("efactor", 2.5), interval_days=s.get("interval_days", 0),
            repetitions=s.get("repetitions", 0), lapses=s.get("lapses", 0),
            last_reviewed=s.get("last_reviewed"), next_review=s.get("next_review"),
            forgetting_probability=round(fp, 3),
            deck=classify_deck(s),
        ),
        synonyms=synonyms,
        antonyms=antonyms,
    )


@router.get("/session", response_model=StudySession)
def get_study_session(size: int = 20, max_new: int = 5):
    """Build a new study session with prioritized words."""
    session_id = str(uuid.uuid4())[:8]
    result = build_session("default", session_size=size, max_new=max_new)

    words = []
    with get_db() as conn:
        for w in result["words"]:
            wid = w.get("word_id") or w.get("id")
            ws = _get_word_with_state(conn, wid)
            if ws:
                words.append(ws)

        # Log session start
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO session_log (session_id, user_id, started_at, words_reviewed) VALUES (?, ?, ?, ?)",
            (session_id, "default", now, 0)
        )

    return StudySession(
        session_id=session_id,
        words=words,
        total_count=len(words),
        new_count=result["new_count"],
        review_count=result["review_count"],
    )


@router.post("/review", response_model=ReviewResponse)
def submit_review(req: ReviewRequest):
    """Submit a review for a word and get updated state."""
    user_id = "default"
    now = datetime.now(timezone.utc).isoformat()

    with get_db() as conn:
        # Get or create word state
        existing = conn.execute(
            "SELECT * FROM word_states WHERE user_id = ? AND word_id = ?",
            (user_id, req.word_id)
        ).fetchone()

        if existing:
            state = dict(existing)
        else:
            state = {
                "user_id": user_id, "word_id": req.word_id,
                "stability": 0, "difficulty": 0.5, "efactor": 2.5,
                "interval_days": 0, "repetitions": 0, "lapses": 0,
                "last_reviewed": None, "next_review": None,
            }

        reps_before = state.get("repetitions", 0)

        # Apply memory update
        if req.response == "know":
            state = update_on_know(state)
        elif req.response == "forgot":
            state = update_on_forgot(state)
        else:
            state = update_on_skip(state)

        # Upsert word state
        conn.execute("""
            INSERT INTO word_states (user_id, word_id, stability, difficulty, efactor,
                interval_days, repetitions, lapses, last_reviewed, next_review)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, word_id) DO UPDATE SET
                stability=excluded.stability, difficulty=excluded.difficulty,
                efactor=excluded.efactor, interval_days=excluded.interval_days,
                repetitions=excluded.repetitions, lapses=excluded.lapses,
                last_reviewed=excluded.last_reviewed, next_review=excluded.next_review
        """, (
            user_id, req.word_id, state["stability"], state["difficulty"],
            state["efactor"], state["interval_days"], state["repetitions"],
            state["lapses"], state["last_reviewed"], state["next_review"],
        ))

        # Log review
        conn.execute(
            "INSERT INTO review_log (user_id, word_id, response, response_time_ms, session_id, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, req.word_id, req.response, req.response_time_ms, req.session_id, now)
        )

        # Update user stats
        xp = calculate_xp(req.response, reps_before)
        stats = conn.execute("SELECT * FROM user_stats WHERE user_id = ?", (user_id,)).fetchone()

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if stats:
            total_xp = stats["total_xp"] + xp
            total_reviews = stats["total_reviews"] + 1
            today_reviews = stats["today_reviews"] + 1 if stats["today_date"] == today else 1

            # Streak logic
            streak = stats["current_streak"]
            longest = stats["longest_streak"]
            last_date = stats["last_study_date"]
            streak_updated = False

            if last_date != today:
                if last_date == (datetime.now(timezone.utc).date().isoformat()):
                    pass  # Same day
                else:
                    from datetime import timedelta
                    yesterday = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
                    if last_date == yesterday:
                        streak += 1
                        streak_updated = True
                    elif last_date:
                        streak = 1
                        streak_updated = True
                    else:
                        streak = 1
                        streak_updated = True
                longest = max(longest, streak)

            level, _ = level_from_xp(total_xp)
            old_level = stats["level"]
            level_up = level > old_level

            conn.execute("""
                UPDATE user_stats SET total_xp=?, level=?, current_streak=?,
                longest_streak=?, last_study_date=?, total_reviews=?,
                today_reviews=?, today_date=? WHERE user_id=?
            """, (total_xp, level, streak, longest, today, total_reviews, today_reviews, today, user_id))
        else:
            total_xp = xp
            level, _ = level_from_xp(total_xp)
            level_up = False
            streak_updated = True
            conn.execute("""
                INSERT INTO user_stats (user_id, total_xp, level, current_streak, longest_streak,
                    last_study_date, total_reviews, daily_goal, today_reviews, today_date)
                VALUES (?, ?, ?, 1, 1, ?, 1, 20, 1, ?)
            """, (user_id, total_xp, level, today, today))

        # Update session log
        if req.session_id:
            if req.response == "know":
                conn.execute("UPDATE session_log SET words_reviewed = words_reviewed + 1, words_correct = words_correct + 1, xp_earned = xp_earned + ? WHERE session_id = ?", (xp, req.session_id))
            elif req.response == "forgot":
                conn.execute("UPDATE session_log SET words_reviewed = words_reviewed + 1, words_forgot = words_forgot + 1, xp_earned = xp_earned + ? WHERE session_id = ?", (xp, req.session_id))
            else:
                conn.execute("UPDATE session_log SET words_reviewed = words_reviewed + 1, words_skipped = words_skipped + 1 WHERE session_id = ?", (req.session_id,))

    fp = forgetting_probability(state["stability"], 0)
    return ReviewResponse(
        word_id=req.word_id,
        response=req.response,
        xp_earned=xp,
        new_state=WordStateOut(
            word_id=req.word_id,
            stability=state["stability"], difficulty=state["difficulty"],
            efactor=state["efactor"], interval_days=state["interval_days"],
            repetitions=state["repetitions"], lapses=state["lapses"],
            last_reviewed=state["last_reviewed"], next_review=state["next_review"],
            forgetting_probability=round(fp, 3), deck=classify_deck(state),
        ),
        streak_updated=streak_updated if 'streak_updated' in dir() else False,
        level_up=level_up if 'level_up' in dir() else False,
    )


@router.post("/session/{session_id}/end", response_model=SessionSummary)
def end_session(session_id: str):
    """End a study session and return summary."""
    user_id = "default"
    now = datetime.now(timezone.utc).isoformat()

    with get_db() as conn:
        conn.execute("UPDATE session_log SET ended_at = ? WHERE session_id = ?", (now, session_id))
        session = conn.execute("SELECT * FROM session_log WHERE session_id = ?", (session_id,)).fetchone()
        stats = conn.execute("SELECT * FROM user_stats WHERE user_id = ?", (user_id,)).fetchone()

    if not session:
        return SessionSummary(
            session_id=session_id, words_reviewed=0, words_correct=0,
            words_forgot=0, words_skipped=0, accuracy=0, xp_earned=0,
            streak=0, level=1, total_xp=0,
        )

    reviewed = session["words_reviewed"]
    correct = session["words_correct"]
    accuracy = (correct / reviewed * 100) if reviewed > 0 else 0

    return SessionSummary(
        session_id=session_id,
        words_reviewed=reviewed,
        words_correct=correct,
        words_forgot=session["words_forgot"],
        words_skipped=session["words_skipped"],
        accuracy=round(accuracy, 1),
        xp_earned=session["xp_earned"],
        streak=stats["current_streak"] if stats else 0,
        level=stats["level"] if stats else 1,
        total_xp=stats["total_xp"] if stats else 0,
    )
