"""Application lifespan management and single-pipeline initialization."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional
from fastapi import FastAPI

from disuruhsuruh_rag.api.auth import get_configured_bearer_token
from disuruhsuruh_rag.api.models import ReadinessState
from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.service.initialization import initialize_rag_pipeline

logger = logging.getLogger(__name__)


def configure_api_logging(raw_level: Optional[str] = None) -> int:
    """Configure disuruhsuruh_rag.* package logging from Settings.log_level without duplicate handlers."""
    if raw_level is None:
        try:
            raw_level = Settings().log_level
        except Exception:
            raw_level = "INFO"

    level_name = str(raw_level).strip().upper()
    level = logging.getLevelNamesMapping().get(level_name, logging.INFO)

    pkg_logger = logging.getLogger("disuruhsuruh_rag")
    pkg_logger.setLevel(level)

    if pkg_logger.handlers:
        return level

    if logging.getLogger().handlers:
        pkg_logger.propagate = True
        return level

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    pkg_logger.addHandler(handler)
    pkg_logger.propagate = False

    return level


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize one shared RAGPipeline on startup without auto-indexing."""
    configure_api_logging()
    app.state.readiness = ReadinessState.STARTING
    app.state.pipeline = None

    if not get_configured_bearer_token():
        logger.error("API startup failed readiness: API_BEARER_TOKEN is missing or empty.")
        app.state.readiness = ReadinessState.FAILED
    else:
        try:
            pipeline = initialize_rag_pipeline(check_collection=True)
            app.state.pipeline = pipeline
            app.state.readiness = ReadinessState.READY
            logger.info("RAG pipeline initialized and API is ready.")
        except Exception as exc:
            # Keep the HTTP server alive so /health remains available and /ready returns 503.
            logger.error("RAG pipeline initialization failed (%s).", type(exc).__name__)
            app.state.pipeline = None
            app.state.readiness = ReadinessState.FAILED

    try:
        yield
    finally:
        app.state.pipeline = None
