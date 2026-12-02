"""FastAPI dependencies for accessing shared application state."""

from fastapi import Request

from disuruhsuruh_rag.api.exceptions import PipelineNotReadyError
from disuruhsuruh_rag.api.models import ReadinessState
from disuruhsuruh_rag.rag.pipeline import RAGPipeline


def get_readiness_state(request: Request) -> ReadinessState:
    """Return the current process readiness state."""
    return getattr(request.app.state, "readiness", ReadinessState.STARTING)


def get_rag_pipeline(request: Request) -> RAGPipeline:
    """Return the initialized shared RAGPipeline, or raise PipelineNotReadyError."""
    readiness = get_readiness_state(request)
    pipeline = getattr(request.app.state, "pipeline", None)
    if readiness != ReadinessState.READY or pipeline is None:
        raise PipelineNotReadyError()
    return pipeline
