"""FastAPI application entry point for a neutral backend shell."""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.database import get_db, init_db

load_dotenv()


def _parse_cors_origins(value: str) -> list[str]:
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    return origins


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize base infrastructure on startup."""
    init_db()
    yield


app = FastAPI(
    title="AdaptLearn API",
    description="Neutral backend shell for the knowledge graph pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(os.getenv("CORS_ALLOW_ORIGINS", "")),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    """Health check endpoint for service and database readiness."""
    with get_db() as conn:
        conn.execute("SELECT 1")

    return {
        "status": "ok",
        "database_url": os.getenv("DATABASE_URL", ""),
        "storage_path": os.getenv("FILE_STORAGE_PATH", ""),
    }
