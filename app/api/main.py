"""FastAPI application entrypoint with CORS, lifespan setup, and centralized error handling."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import configure_logging
from app.core.db import get_db_manager
from app.core.llm import LLMUnavailableError

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize SQLite tables on server startup."""
    get_db_manager().create_tables()
    logger.info("Company-Smart Mock Interview Coach API started.")
    yield
    logger.info("Company-Smart Mock Interview Coach API shutting down.")


def create_app() -> FastAPI:
    """Application factory for runtime and pytest TestClient."""
    app = FastAPI(
        title="Company-Smart Mock Interview Coach API",
        description=(
            "Multi-agent backend powering company-specific mock interviews grounded in a "
            "10-year institutional interview archive."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(LLMUnavailableError)
    async def llm_unavailable_handler(_request: Request, exc: LLMUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected server error occurred. Please check server logs."},
        )

    app.include_router(router)
    return app


app = create_app()
