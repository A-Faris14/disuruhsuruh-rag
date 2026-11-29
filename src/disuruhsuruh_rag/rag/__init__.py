"""Core RAG pipeline orchestration for Disuruhsuruh RAG."""

from disuruhsuruh_rag.rag.context import build_context, format_single_document
from disuruhsuruh_rag.rag.exceptions import (
    RAGEmptyResponseError,
    RAGError,
    RAGGenerationError,
    RAGUnavailableError,
    RAGInvalidQueryError,
    RAGPromptError,
    RAGRetrievalError,
)
from disuruhsuruh_rag.rag.models import (
    RAGResponse,
    ResponseStatus,
    SourceReference,
)
from disuruhsuruh_rag.rag.pipeline import (
    RAGPipeline,
    detect_response_status,
    parse_llm_response_with_protocol,
)
from disuruhsuruh_rag.rag.prompt import (
    DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE,
    DEFAULT_SYSTEM_INSTRUCTION,
    build_grounded_prompt,
    build_system_instruction,
)

__all__ = [
    "RAGPipeline",
    "RAGResponse",
    "ResponseStatus",
    "SourceReference",
    "RAGError",
    "RAGInvalidQueryError",
    "RAGRetrievalError",
    "RAGPromptError",
    "RAGGenerationError",
    "RAGUnavailableError",
    "RAGEmptyResponseError",
    "build_context",
    "format_single_document",
    "build_grounded_prompt",
    "build_system_instruction",
    "DEFAULT_SYSTEM_INSTRUCTION",
    "DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE",
    "detect_response_status",
    "parse_llm_response_with_protocol",
]

