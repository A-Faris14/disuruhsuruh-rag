"""Data models and exception definitions for vector store operations."""

from typing import Dict, Optional, Union
from pydantic import BaseModel, Field

PrimitiveMetadataValue = Union[str, int, float, bool]


class VectorStoreError(Exception):
    """Base exception for vector store operations."""
    pass


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when vector store configuration is missing, invalid, or unsupported."""
    pass


class CollectionConfigurationError(VectorStoreError):
    """Raised when collection settings or distance metrics are invalid or incompatible."""
    pass


class VectorDimensionMismatchError(VectorStoreError):
    """Raised when vector dimensions do not match collection configuration."""
    pass


class VectorStoreInsertionError(VectorStoreError):
    """Raised when insertion or upsert into the vector store fails."""
    pass


class PromotionNotAppliedError(VectorStoreError):
    """Raised when alias promotion fails cleanly and the previous active target remains intact."""
    pass


class PromotionAmbiguousError(VectorStoreError):
    """Raised when promotion outcome is unknown or requires manual inspection; staging preserved."""
    pass


class CollectionInfo(BaseModel):
    """Summary information about a vector database collection."""

    name: str = Field(..., description="Name of the vector store collection")
    record_count: int = Field(..., ge=0, description="Total number of items in the collection")
    distance_metric: str = Field(..., description="Configured distance space (e.g. cosine)")
    metadata: Dict[str, object] = Field(default_factory=dict, description="Collection metadata")


class VectorSearchMatch(BaseModel):
    """Backend-agnostic similarity search hit returned by a vector store."""

    id: str = Field(..., description="Unique document identifier (e.g. FAQ001)")
    text: str = Field(..., description="Indexed document text content")
    metadata: Dict[str, PrimitiveMetadataValue] = Field(
        default_factory=dict,
        description="Preserved primitive metadata dictionary",
    )
    cosine_distance: float = Field(..., description="Cosine distance (0.0 = identical)")
    similarity: float = Field(..., description="Cosine similarity (1.0 - cosine_distance)")
