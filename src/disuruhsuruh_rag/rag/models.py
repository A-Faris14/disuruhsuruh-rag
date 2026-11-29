"""Data models for the RAG pipeline."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ResponseStatus(str, Enum):
    """Status indicating whether the response is fully/partially grounded or context is insufficient."""

    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class SourceReference(BaseModel):
    """Structured reference to a retrieved FAQ document used as factual grounding."""

    document_id: str = Field(..., description="FAQ document identifier (e.g. FAQ001)")
    category: str = Field(..., description="FAQ business category (e.g. layanan, pemesanan)")
    rank: int = Field(..., ge=1, description="Relevance rank from retrieval (1 = most relevant)")
    similarity: Optional[float] = Field(default=None, description="Cosine similarity score (0.0 - 1.0)")
    cosine_distance: Optional[float] = Field(default=None, description="Raw cosine distance")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Source metadata fields associated with this FAQ entry",
    )


class RAGResponse(BaseModel):
    """Structured end-to-end response produced by the RAG pipeline."""

    query: str = Field(..., description="Original user query")
    answer: str = Field(..., description="Generated answer text")
    status: ResponseStatus = Field(
        ...,
        description="Response status ('answered' or 'insufficient_context')",
    )
    sources: List[SourceReference] = Field(
        default_factory=list,
        description="Retrieved FAQ source references",
    )
    retrieval_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Execution metadata from the retrieval engine",
    )
    llm_provider: str = Field(..., description="LLM provider name that generated the answer")
    llm_model: str = Field(..., description="LLM model name used for generation")
    llm_tokens: Optional[Dict[str, Optional[int]]] = Field(
        default=None,
        description="Token consumption details (input_tokens, output_tokens, total_tokens)",
    )
    generation_duration_seconds: float = Field(
        ...,
        ge=0.0,
        description="Duration of LLM generation in seconds",
    )
    total_duration_seconds: float = Field(
        ...,
        ge=0.0,
        description="Total duration of retrieval, prompt construction, and generation in seconds",
    )
