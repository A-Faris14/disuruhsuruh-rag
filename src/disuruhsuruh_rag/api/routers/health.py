"""Public liveness and readiness endpoints."""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from disuruhsuruh_rag.api.dependencies import get_readiness_state
from disuruhsuruh_rag.api.models import HealthResponse, ReadinessState, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
def health_check() -> HealthResponse:
    """Public liveness probe returning 200 while the HTTP process is alive."""
    return HealthResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadyResponse}},
)
def readiness_check(request: Request) -> JSONResponse | ReadyResponse:
    """Public readiness probe returning 200 only when the pipeline is READY."""
    readiness = get_readiness_state(request)
    if readiness == ReadinessState.READY:
        return ReadyResponse(status="ready")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ReadyResponse(status="not_ready").model_dump(),
    )
