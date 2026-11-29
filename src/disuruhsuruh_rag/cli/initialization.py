"""Compatibility wrapper delegating RAG initialization to the shared service layer."""

from disuruhsuruh_rag.service.exceptions import CollectionNotIndexedError
from disuruhsuruh_rag.service.initialization import (
    initialize_rag_pipeline,
    verify_knowledge_base_indexed,
)

__all__ = [
    "CollectionNotIndexedError",
    "initialize_rag_pipeline",
    "verify_knowledge_base_indexed",
]
