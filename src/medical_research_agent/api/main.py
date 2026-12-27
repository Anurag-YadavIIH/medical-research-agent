"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from medical_research_agent import __version__
from medical_research_agent.api.routes import health, projects, research
from medical_research_agent.api.schemas import DISCLAIMER
from medical_research_agent.database.session import dispose_engine
from medical_research_agent.logging_config import configure_logging

# The Streamlit page. It calls the API from its server, so it works on any address without CORS.
LOCAL_WEB_PAGE = ["http://localhost:8501", "http://127.0.0.1:8501"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    yield
    await dispose_engine()


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Medical Research Agent",
        version=__version__,
        description=(
            "Multi-agent biomedical evidence synthesis.\n\n" f"**Disclaimer:** {DISCLAIMER}"
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=LOCAL_WEB_PAGE,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, tags=["health"])
    app.include_router(research.router, tags=["research"])
    app.include_router(projects.router, tags=["projects"])
    return app


app = create_app()
