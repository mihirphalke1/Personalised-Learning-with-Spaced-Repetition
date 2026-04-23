"""
Settings API routes.
"""

import json
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from backend.database import get_db, reset_db, init_db
from backend.models import SettingsOut, SettingsUpdate

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("", response_model=SettingsOut)
def get_settings():
    """Get current user settings."""
    with get_db() as conn:
        stats = conn.execute(
            "SELECT * FROM user_stats WHERE user_id = 'default'"
        ).fetchone()

    if not stats:
        return SettingsOut()

    return SettingsOut(
        daily_goal=stats["daily_goal"],
    )


@router.put("")
def update_settings(update: SettingsUpdate):
    """Update user settings."""
    with get_db() as conn:
        if update.daily_goal is not None:
            conn.execute(
                "UPDATE user_stats SET daily_goal = ? WHERE user_id = 'default'",
                (update.daily_goal,)
            )
    return {"status": "ok"}


@router.post("/reset")
def reset_progress():
    """Reset all user progress. Words are preserved."""
    with get_db() as conn:
        conn.execute("DELETE FROM word_states WHERE user_id = 'default'")
        conn.execute("DELETE FROM review_log WHERE user_id = 'default'")
        conn.execute("DELETE FROM session_log WHERE user_id = 'default'")
        conn.execute("""
            UPDATE user_stats SET total_xp=0, level=1, current_streak=0,
            longest_streak=0, last_study_date=NULL, total_reviews=0,
            today_reviews=0, today_date=NULL WHERE user_id='default'
        """)
    return {"status": "reset"}


@router.get("/export")
def export_data():
    """Export all user data as JSON."""
    with get_db() as conn:
        stats = conn.execute("SELECT * FROM user_stats WHERE user_id = 'default'").fetchone()
        states = conn.execute("SELECT * FROM word_states WHERE user_id = 'default'").fetchall()
        reviews = conn.execute("SELECT * FROM review_log WHERE user_id = 'default' ORDER BY timestamp DESC LIMIT 1000").fetchall()
        sessions = conn.execute("SELECT * FROM session_log WHERE user_id = 'default' ORDER BY started_at DESC LIMIT 100").fetchall()

    return JSONResponse({
        "user_stats": dict(stats) if stats else {},
        "word_states": [dict(s) for s in states],
        "review_history": [dict(r) for r in reviews],
        "sessions": [dict(s) for s in sessions],
    })
