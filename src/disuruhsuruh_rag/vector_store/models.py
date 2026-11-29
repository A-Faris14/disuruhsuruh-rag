"""Data models and exception definitions for vector store operations."""

from pathlib import Path
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field

PrimitiveMetadataValue = Union[str, int, float, bool]


class VectorStoreError(Exception):
    """Base exception for vector store operations."""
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


class CollectionInfo(BaseModel):
    """Summary information about a vector database collection."""

    name: str = Field(..., description="Name of the ChromaDB collection")
    record_count: int = Field(..., ge=0, description="Total number of items in the collection")
    distance_metric: str = Field(..., description="Configured distance space (e.g. cosine)")
    metadata: Dict[str, object] = Field(default_factory=dict, description="Collection metadata")
