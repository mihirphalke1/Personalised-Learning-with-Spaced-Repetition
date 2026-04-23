"""
Progress and analytics API routes.
"""

from datetime import datetime, timezone, timedelta
from fastapi import APIRouter

from backend.database import get_db
from backend.models import DashboardStats, ProgressData, DailyProgress, ClusterMastery
from backend.engine.memory import (
    forgetting_probability, days_since, classify_deck, level_from_xp,
)

router = APIRouter(prefix="/api/progress", tags=["progress"])


@router.get("/dashboard", response_model=DashboardStats)
def get_dashboard():
    """Get dashboard statistics."""
    user_id = "default"
    with get_db() as conn:
        total_words = conn.execute("SELECT COUNT(*) as c FROM words").fetchone()["c"]

        states = conn.execute(
            "SELECT * FROM word_states WHERE user_id = ?", (user_id,)
        ).fetchall()

        stats = conn.execute(
            "SELECT * FROM user_stats WHERE user_id = ?", (user_id,)
        ).fetchone()

        # 7-day accuracy
        week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        reviews_7d = conn.execute(
            "SELECT response FROM review_log WHERE user_id = ? AND timestamp >= ?",
            (user_id, week_ago)
        ).fetchall()

    due = 0
    mastered = 0
    learning = 0
    forgotten = 0
    new = total_words
    retention_sum = 0.0
    retention_count = 0

    now_iso = datetime.now(timezone.utc).isoformat()
    for s in states:
        s = dict(s)
        d = classify_deck(s)
        if d == "mastered":
            mastered += 1
        elif d == "forgotten":
            forgotten += 1
        elif d == "learning":
            learning += 1

        if s.get("repetitions", 0) > 0:
            new -= 1

        if s.get("next_review") and s["next_review"] <= now_iso and s.get("repetitions", 0) > 0:
            due += 1

        if s.get("stability", 0) > 0:
            elapsed = days_since(s.get("last_reviewed"))
            ret = 1.0 - forgetting_probability(s["stability"], elapsed)
            retention_sum += ret
            retention_count += 1

    new = max(0, new)

    correct_7d = sum(1 for r in reviews_7d if r["response"] == "know")
    total_7d = len([r for r in reviews_7d if r["response"] != "skip"])
    accuracy_7d = (correct_7d / total_7d * 100) if total_7d > 0 else 0
    retention_avg = (retention_sum / retention_count * 100) if retention_count > 0 else 0

    total_xp = stats["total_xp"] if stats else 0
    level, level_progress = level_from_xp(total_xp)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    return DashboardStats(
        total_words=total_words, words_due=due, words_mastered=mastered,
        words_learning=learning, words_forgotten=forgotten, words_new=new,
        total_xp=total_xp, level=level, level_progress=level_progress,
        current_streak=stats["current_streak"] if stats else 0,
        longest_streak=stats["longest_streak"] if stats else 0,
        today_reviews=stats["today_reviews"] if stats and stats["today_date"] == today else 0,
        daily_goal=stats["daily_goal"] if stats else 20,
        accuracy_7d=round(accuracy_7d, 1),
        retention_avg=round(retention_avg, 1),
    )


@router.get("/weekly", response_model=list[DailyProgress])
def get_weekly():
    """Get daily progress for the last 7 days."""
    user_id = "default"
    days = []
    with get_db() as conn:
        for i in range(6, -1, -1):
            date = (datetime.now(timezone.utc) - timedelta(days=i)).strftime("%Y-%m-%d")
            start = f"{date}T00:00:00"
            end = f"{date}T23:59:59"

            reviews = conn.execute(
                "SELECT response FROM review_log WHERE user_id = ? AND timestamp >= ? AND timestamp <= ?",
                (user_id, start, end)
            ).fetchall()

            correct = sum(1 for r in reviews if r["response"] == "know")
            forgot = sum(1 for r in reviews if r["response"] == "forgot")
            skipped = sum(1 for r in reviews if r["response"] == "skip")

            sessions = conn.execute(
                "SELECT COALESCE(SUM(xp_earned), 0) as xp FROM session_log WHERE user_id = ? AND started_at >= ? AND started_at <= ?",
                (user_id, start, end)
            ).fetchone()

            days.append(DailyProgress(
                date=date, reviews=len(reviews), correct=correct,
                forgot=forgot, skipped=skipped, xp=sessions["xp"],
            ))
    return days


@router.get("/clusters", response_model=list[ClusterMastery])
def get_clusters():
    """Get per-cluster mastery statistics."""
    user_id = "default"
    with get_db() as conn:
        rows = conn.execute("""
            SELECT w.cluster, ws.stability, ws.last_reviewed, ws.repetitions
            FROM words w
            LEFT JOIN word_states ws ON ws.word_id = w.id AND ws.user_id = ?
        """, (user_id,)).fetchall()

    clusters: dict[str, dict] = {}
    for r in rows:
        c = r["cluster"]
        if c not in clusters:
            clusters[c] = {"retention_sum": 0, "count": 0, "mastered": 0}
        clusters[c]["count"] += 1

        stab = r["stability"] or 0
        reps = r["repetitions"] or 0
        if stab > 0 and reps > 0:
            elapsed = days_since(r["last_reviewed"])
            ret = 1.0 - forgetting_probability(stab, elapsed)
            clusters[c]["retention_sum"] += ret
            if stab >= 15 and reps >= 3:
                clusters[c]["mastered"] += 1

    result = []
    for c, data in sorted(clusters.items()):
        avg = (data["retention_sum"] / data["count"] * 100) if data["count"] > 0 else 0
        result.append(ClusterMastery(
            cluster=c, avg_retention=round(avg, 1),
            word_count=data["count"], mastered_count=data["mastered"],
        ))
    return result
