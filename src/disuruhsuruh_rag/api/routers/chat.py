"""Protected chat endpoint delegating to the shared RAG pipeline."""

from fastapi import APIRouter, Depends, status

from disuruhsuruh_rag.api.auth import verify_bearer_token
from disuruhsuruh_rag.api.dependencies import get_rag_pipeline
from disuruhsuruh_rag.api.models import ChatRequest, ChatResponse, ErrorResponse
from disuruhsuruh_rag.rag.pipeline import RAGPipeline

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
        status.HTTP_502_BAD_GATEWAY: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
def chat(
    payload: ChatRequest,
    _: None = Depends(verify_bearer_token),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> ChatResponse:
    """Answer a customer inquiry synchronously using the shared RAG pipeline."""
    rag_response = pipeline.answer(query=payload.query)
    return ChatResponse.from_rag_response(rag_response)
