"""Public Pydantic schemas and readiness state for API v1."""

import re
from enum import Enum
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from disuruhsuruh_rag.rag.models import RAGResponse, ResponseStatus

MAX_QUERY_LENGTH = 1000

_INTERNAL_DOC_ID_PATTERN = r"(?:FAQ[ \t\u202f\xa0]*)?(?:BIZ-\d+|WEB-\d+|FAQ-?\d+)"
_CITATION_TOKEN_PATTERN = (
    rf"(?:\[[ \t\u202f\xa0]*{_INTERNAL_DOC_ID_PATTERN}[ \t\u202f\xa0]*\](?!\()"
    rf"|【[ \t\u202f\xa0]*{_INTERNAL_DOC_ID_PATTERN}[ \t\u202f\xa0]*】)"
)
_CITATION_RE = re.compile(_CITATION_TOKEN_PATTERN, re.IGNORECASE)
_PAREN_CITATION_WRAPPER_RE = re.compile(
    rf"\([ \t\u202f\xa0]*(?:(?:lihat|referensi|sumber)[ \t\u202f\xa0]*:?[ \t\u202f\xa0]*)?"
    rf"{_CITATION_TOKEN_PATTERN}(?:[ \t\u202f\xa0]*(?:,|dan|&)[ \t\u202f\xa0]*{_CITATION_TOKEN_PATTERN})*"
    rf"[ \t\u202f\xa0]*\)",
    re.IGNORECASE,
)


def _strip_public_citations(text: str) -> str:
    """Remove internal document-ID citation markers from customer-facing answer text."""
    if not text:
        return text

    cleaned = _PAREN_CITATION_WRAPPER_RE.sub("", text)
    cleaned = _CITATION_RE.sub("", cleaned)

    normalized_lines: List[str] = []
    for line in cleaned.splitlines():
        if not line.strip():
            normalized_lines.append("")
            continue
        leading_len = len(line) - len(line.lstrip(" \t"))
        leading = line[:leading_len]
        body = line[leading_len:].strip(" \t\u202f\xa0")
        body = re.sub(r"[ \t\u202f\xa0]{2,}", " ", body)
        body = re.sub(r"[ \t\u202f\xa0]+([.,:;!?])", r"\1", body)
        body = re.sub(r",[ \t\u202f\xa0]*([.!?])", r"\1", body)
        normalized_lines.append(f"{leading}{body}" if body else "")

    return "\n".join(normalized_lines).strip()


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
            answer=_strip_public_citations(rag_response.answer),
            status=rag_response.status,
            sources=public_sources,
        )


class ErrorResponse(BaseModel):
    """Sanitized public error response."""

    detail: str
