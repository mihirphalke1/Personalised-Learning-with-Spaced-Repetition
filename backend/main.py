"""
FastAPI application entry point for the GRE Vocab Trainer backend.
"""

import sys
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path so 'backend' package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import init_db, get_db
from backend.routes import study, words, progress, graph, settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and seed data on startup."""
    init_db()

    # Check if words are already seeded
    with get_db() as conn:
        count = conn.execute("SELECT COUNT(*) as c FROM words").fetchone()["c"]

    if count == 0:
        try:
            from backend.seed_data import seed
            seed()
            print(f"✓ Database seeded with words")
        except ImportError:
            print("⚠ seed_data.py not found — database is empty. Please create backend/seed_data.py")
        except Exception as e:
            print(f"⚠ Seeding failed: {e}")

    # Ensure default user stats exist
    with get_db() as conn:
        existing = conn.execute("SELECT * FROM user_stats WHERE user_id = 'default'").fetchone()
        if not existing:
            conn.execute(
                "INSERT INTO user_stats (user_id, total_xp, level, current_streak, longest_streak, daily_goal) VALUES ('default', 0, 1, 0, 0, 20)"
            )

    yield


app = FastAPI(
    title="GRE Vocab Trainer API",
    description="Adaptive vocabulary learning with SM-2 scheduling and knowledge graph",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow Next.js dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount route modules
app.include_router(study.router)
app.include_router(words.router)
app.include_router(progress.router)
app.include_router(graph.router)
app.include_router(settings.router)


@app.get("/api/health")
def health():
    """Health check endpoint."""
    with get_db() as conn:
        word_count = conn.execute("SELECT COUNT(*) as c FROM words").fetchone()["c"]
    return {"status": "ok", "words": word_count}
