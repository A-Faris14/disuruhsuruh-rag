"""Data models and exception definitions for retrieval subsystem."""

from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field

PrimitiveMetadataValue = Union[str, int, float, bool]


class RetrievalError(Exception):
    """Base exception for retrieval operations."""
    pass


class InvalidQueryError(RetrievalError):
    """Raised when query is empty, whitespace only, or invalid."""
    pass


class InvalidTopKError(RetrievalError):
    """Raised when top_k is zero, negative, or invalid."""
    pass


class CollectionNotFoundError(RetrievalError):
    """Raised when the target collection does not exist in ChromaDB."""
    pass


class EmptyCollectionError(RetrievalError):
    """Raised when the collection exists but contains zero documents."""
    pass


class RetrievalDimensionMismatchError(RetrievalError):
    """Raised when query embedding dimensions do not match collection configuration."""
    pass


class RetrievedDocument(BaseModel):
    """Structured representation of a single retrieved document."""

    id: str = Field(..., description="Unique document ID (e.g. FAQ001)")
    text: str = Field(..., description="Original document text content")
    metadata: Dict[str, PrimitiveMetadataValue] = Field(
        default_factory=dict,
        description="Primitive metadata dictionary",
    )
    cosine_distance: float = Field(..., description="Raw cosine distance from ChromaDB (0.0=identical)")
    similarity: float = Field(..., description="Derived cosine similarity (1.0 - cosine_distance)")
    rank: int = Field(..., ge=1, description="Relevance rank (1 = most relevant)")


class RetrievalResponse(BaseModel):
    """Structured response representing the complete retrieval result for a query."""

    query: str = Field(..., description="Original user query")
    collection_name: str = Field(..., description="ChromaDB collection searched")
    embedding_provider: str = Field(..., description="Embedding provider name")
    embedding_model: str = Field(..., description="Embedding model name")
    embedding_dimensions: int = Field(..., gt=0, description="Embedding dimension used")
    requested_top_k: int = Field(..., gt=0, description="Requested top_k document count")
    retrieved_count: int = Field(..., ge=0, description="Actual number of documents retrieved")
    documents: List[RetrievedDocument] = Field(
        default_factory=list,
        description="Retrieved documents sorted by relevance (descending similarity)",
    )
    duration_seconds: float = Field(..., ge=0.0, description="Execution time in seconds")
