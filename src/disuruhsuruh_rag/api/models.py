"""Public Pydantic schemas and readiness state for API v1."""

from enum import Enum
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from disuruhsuruh_rag.rag.models import RAGResponse, ResponseStatus

MAX_QUERY_LENGTH = 1000


class ReadinessState(str, Enum):
    """Lifecycle readiness states for the API process."""

    STARTING = "starting"
    READY = "ready"
    FAILED = "failed"


class HealthResponse(BaseModel):
    """Public liveness response."""

    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    """Public readiness response."""

    status: Literal["ready", "not_ready"]


class ChatRequest(BaseModel):
    """Public chat request payload containing only the user query."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., description="Customer inquiry text")

    @field_validator("query", mode="before")
    @classmethod
    def validate_query(cls, value: object) -> str:
        """Ensure query is a non-empty string within the API v1 length limit."""
        if not isinstance(value, str):
            raise ValueError("query must be a string")
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("query must not be empty or whitespace only")
        if len(trimmed) > MAX_QUERY_LENGTH:
            raise ValueError(f"query must not exceed {MAX_QUERY_LENGTH} characters")
        return trimmed


class PublicSource(BaseModel):
    """Sanitized public source reference without internal identifiers or metadata."""

    category: str
    rank: int = Field(..., ge=1)
    similarity: Optional[float] = None


class ChatResponse(BaseModel):
    """Public chat response projected from internal RAGResponse."""

    query: str
    answer: str
    status: ResponseStatus
    sources: List[PublicSource] = Field(default_factory=list)

    @classmethod
    def from_rag_response(cls, rag_response: RAGResponse) -> "ChatResponse":
        """Project an internal RAGResponse into the sanitized public schema."""
        public_sources = [
            PublicSource(
                category=src.category,
                rank=src.rank,
                similarity=src.similarity,
            )
            for src in rag_response.sources
        ]
        return cls(
            query=rag_response.query,
            answer=rag_response.answer,
            status=rag_response.status,
            sources=public_sources,
        )


class ErrorResponse(BaseModel):
    """Sanitized public error response."""

    detail: str
