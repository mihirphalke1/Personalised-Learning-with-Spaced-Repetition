"""FastAPI application entry point."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from prism import __version__
from prism.api.routers import analytics, graph, learner, session
from prism.api.schemas import HealthResponse
from prism.api.state import get_state


def create_app() -> FastAPI:
    app = FastAPI(
        title="PRISM API",
        version=__version__,
        description=(
            "Personalised Reinforcement-based Intelligent Spaced Memorization. "
            "Exposes session lifecycle, knowledge-graph, and analytics endpoints."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(learner.router)
    app.include_router(session.router)
    app.include_router(graph.router)
    app.include_router(analytics.router)

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        state = get_state()
        return HealthResponse(
            status="ok",
            version=__version__,
            policy_loaded=state.policy_loaded,
            graph_loaded=state.graph_loaded,
            n_concepts=state.n_concepts,
        )

    return app


app = create_app()
