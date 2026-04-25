"""Database setup for a neutral backend shell.

Current implementation supports SQLite connection strings of the form
`sqlite:///relative/path.db` or `sqlite:////absolute/path.db`.
"""

import os
import sqlite3
from contextlib import contextmanager


def _sqlite_path_from_url(database_url: str) -> str:
    if not database_url.startswith("sqlite:///"):
        raise ValueError(
            "Only sqlite DATABASE_URL values are supported. "
            "Expected format: sqlite:///path/to/db.sqlite3"
        )

    raw_path = database_url.replace("sqlite:///", "", 1)
    return raw_path if os.path.isabs(raw_path) else os.path.abspath(raw_path)


def _get_database_url() -> str:
    value = os.getenv("DATABASE_URL")
    if value:
        return value

    default_path = os.path.join(os.path.dirname(__file__), "app.sqlite3")
    return f"sqlite:///{default_path}"


def get_connection() -> sqlite3.Connection:
    """Get a new SQLite connection with row factory enabled."""
    db_path = _sqlite_path_from_url(_get_database_url())
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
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


def init_db() -> None:
    """Initialize minimal generic schema. Safe to call multiple times."""
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS app_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
