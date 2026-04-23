"""
SQLite database setup and schema management for the GRE Vocab Trainer.
Uses a single file-based SQLite database with migration-friendly schema.
"""

import sqlite3
import os
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(__file__), "gre_vocab.db")


def get_connection() -> sqlite3.Connection:
    """Get a new database connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def get_db():
    """Context manager for database connections."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Initialize the database schema. Safe to call multiple times."""
    with get_db() as conn:
        conn.executescript("""
            -- Words (static reference data)
            CREATE TABLE IF NOT EXISTS words (
                id TEXT PRIMARY KEY,
                word TEXT NOT NULL,
                phonetic TEXT,
                part_of_speech TEXT,
                definitions TEXT,           -- JSON array of strings
                example_sentence TEXT,
                cluster TEXT,
                difficulty REAL DEFAULT 0.5,
                frequency INTEGER DEFAULT 3  -- GRE frequency 1-5
            );

            -- Synonym / antonym edges (knowledge graph)
            CREATE TABLE IF NOT EXISTS word_edges (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                weight REAL DEFAULT 0.8,
                relation TEXT DEFAULT 'synonym',
                PRIMARY KEY (source_id, target_id),
                FOREIGN KEY (source_id) REFERENCES words(id),
                FOREIGN KEY (target_id) REFERENCES words(id)
            );

            -- Per-user, per-word memory state
            CREATE TABLE IF NOT EXISTS word_states (
                user_id TEXT NOT NULL DEFAULT 'default',
                word_id TEXT NOT NULL,
                stability REAL DEFAULT 0.0,
                difficulty REAL DEFAULT 0.5,
                efactor REAL DEFAULT 2.5,
                interval_days REAL DEFAULT 0.0,
                repetitions INTEGER DEFAULT 0,
                lapses INTEGER DEFAULT 0,
                last_reviewed TEXT,          -- ISO timestamp
                next_review TEXT,            -- ISO timestamp
                PRIMARY KEY (user_id, word_id),
                FOREIGN KEY (word_id) REFERENCES words(id)
            );

            -- Review history (behavioral signals)
            CREATE TABLE IF NOT EXISTS review_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                word_id TEXT NOT NULL,
                response TEXT NOT NULL,      -- 'know' | 'forgot' | 'skip'
                response_time_ms INTEGER,
                session_id TEXT,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (word_id) REFERENCES words(id)
            );

            -- User stats
            CREATE TABLE IF NOT EXISTS user_stats (
                user_id TEXT PRIMARY KEY DEFAULT 'default',
                total_xp INTEGER DEFAULT 0,
                level INTEGER DEFAULT 1,
                current_streak INTEGER DEFAULT 0,
                longest_streak INTEGER DEFAULT 0,
                last_study_date TEXT,
                total_reviews INTEGER DEFAULT 0,
                daily_goal INTEGER DEFAULT 20,
                today_reviews INTEGER DEFAULT 0,
                today_date TEXT
            );

            -- Session logs
            CREATE TABLE IF NOT EXISTS session_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL DEFAULT 'default',
                started_at TEXT NOT NULL,
                ended_at TEXT,
                words_reviewed INTEGER DEFAULT 0,
                words_correct INTEGER DEFAULT 0,
                words_forgot INTEGER DEFAULT 0,
                words_skipped INTEGER DEFAULT 0,
                xp_earned INTEGER DEFAULT 0
            );

            -- Indexes for common queries
            CREATE INDEX IF NOT EXISTS idx_word_states_user ON word_states(user_id);
            CREATE INDEX IF NOT EXISTS idx_word_states_next ON word_states(user_id, next_review);
            CREATE INDEX IF NOT EXISTS idx_review_log_user ON review_log(user_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_review_log_word ON review_log(word_id);
            CREATE INDEX IF NOT EXISTS idx_session_log_user ON session_log(user_id, started_at);
        """)


def reset_db():
    """Drop and recreate the database. Use with caution."""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    init_db()
