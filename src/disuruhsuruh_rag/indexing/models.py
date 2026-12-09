"""Data models for knowledge base indexing operations."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class IndexingResult(BaseModel):
    """Structured report of an indexing pipeline run."""

    collection_name: str = Field(..., description="Target ChromaDB collection name")
    embedding_provider: str = Field(..., description="Active embedding provider name")
    embedding_model: str = Field(..., description="Active embedding model name")
    embedding_dimensions: int = Field(..., gt=0, description="Embedding dimension used")
    faq_entries_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Number of loaded FAQ entries (None for non-FAQ document formats)",
    )
    documents_count: int = Field(..., ge=0, description="Number of processed documents")
    indexed_records_count: int = Field(..., ge=0, description="Number of records written to ChromaDB")
    batch_size: int = Field(..., gt=0, description="Batch size used during embedding and upsert")
    force_reindex: bool = Field(..., description="Whether force re-indexing was performed")
    success: bool = Field(..., description="Whether the entire indexing process succeeded")
    duration_seconds: float = Field(..., ge=0.0, description="Execution time in seconds")
    error_message: Optional[str] = Field(default=None, description="Error message if indexing failed")
