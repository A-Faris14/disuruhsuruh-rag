"""Sanitized HTTP exception mapping for API v1."""

import logging
from typing import Iterator
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from disuruhsuruh_rag.embeddings.models import EmbeddingProviderError
from disuruhsuruh_rag.llm.exceptions import LLMError
from disuruhsuruh_rag.rag.exceptions import (
    RAGEmptyResponseError,
    RAGGenerationError,
    RAGInvalidQueryError,
    RAGPromptError,
    RAGRetrievalError,
    RAGUnavailableError,
)

logger = logging.getLogger(__name__)


class PipelineNotReadyError(Exception):
    """Raised when a chat request arrives while the pipeline is not READY."""


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its causal/wrapped chain without infinite loops."""
    seen: set[int] = set()
    current: OptionalException = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        next_exc = getattr(current, "original_error", None)
        if next_exc is None:
            next_exc = current.__cause__ or current.__context__
        current = next_exc


OptionalException = BaseException | None


def _is_upstream_retrieval_failure(exc: RAGRetrievalError) -> bool:
    """Return True if RAGRetrievalError was caused by an upstream embedding provider error."""
    for item in _iter_exception_chain(exc):
        if isinstance(item, EmbeddingProviderError):
            return True
    return False


def _json_error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


def register_exception_handlers(app: FastAPI) -> None:
    """Register sanitized exception handlers on the FastAPI application."""

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Return static message so raw user query values are never echoed back.
        return _json_error(
            422,
            "Invalid request payload.",
        )

    @app.exception_handler(PipelineNotReadyError)
    async def handle_not_ready(
        request: Request, exc: PipelineNotReadyError
    ) -> JSONResponse:
        return _json_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Service is not ready.",
        )

    @app.exception_handler(RAGInvalidQueryError)
    async def handle_invalid_query(
        request: Request, exc: RAGInvalidQueryError
    ) -> JSONResponse:
        return _json_error(
            422,
            "Invalid query.",
        )

    @app.exception_handler(RAGUnavailableError)
    async def handle_rag_unavailable(
        request: Request, exc: RAGUnavailableError
    ) -> JSONResponse:
        logger.warning("Upstream LLM unavailable (%s)", type(exc).__name__)
        return _json_error(
            status.HTTP_502_BAD_GATEWAY,
            "Upstream AI service is temporarily unavailable.",
        )

    @app.exception_handler(RAGEmptyResponseError)
    async def handle_empty_response(
        request: Request, exc: RAGEmptyResponseError
    ) -> JSONResponse:
        logger.warning("Upstream LLM returned empty response (%s)", type(exc).__name__)
        return _json_error(
            status.HTTP_502_BAD_GATEWAY,
            "Upstream AI service returned an unusable response.",
        )

    @app.exception_handler(RAGGenerationError)
    async def handle_generation_error(
        request: Request, exc: RAGGenerationError
    ) -> JSONResponse:
        if isinstance(exc.original_error, LLMError):
            logger.error(
                "Upstream LLM generation failure (%s -> %s)",
                type(exc).__name__,
                type(exc.original_error).__name__,
            )
            return _json_error(
                status.HTTP_502_BAD_GATEWAY,
                "Upstream AI service error.",
            )
        logger.error("Internal generation failure (%s)", type(exc).__name__)
        return _json_error(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal server error.",
        )

    @app.exception_handler(RAGRetrievalError)
    async def handle_retrieval_error(
        request: Request, exc: RAGRetrievalError
    ) -> JSONResponse:
        if _is_upstream_retrieval_failure(exc):
            logger.error("Upstream embedding failure (%s)", type(exc).__name__)
            return _json_error(
                status.HTTP_502_BAD_GATEWAY,
                "Upstream embedding service error.",
            )
        logger.error("Internal retrieval failure (%s)", type(exc).__name__)
        return _json_error(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal server error.",
        )

    @app.exception_handler(RAGPromptError)
    async def handle_prompt_error(
        request: Request, exc: RAGPromptError
    ) -> JSONResponse:
        logger.error("Internal prompt failure (%s)", type(exc).__name__)
        return _json_error(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal server error.",
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("Unexpected API error (%s)", type(exc).__name__)
        return _json_error(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal server error.",
        )
