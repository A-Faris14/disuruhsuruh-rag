"""Centralized factory for creating the configured vector store backend."""

from typing import Optional

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.vector_store.base import BaseVectorStore
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store.models import VectorStoreConfigurationError
from disuruhsuruh_rag.vector_store.qdrant import QdrantVectorStore


def create_vector_store(settings: Optional[Settings] = None) -> BaseVectorStore:
    """Create and return the configured BaseVectorStore implementation."""
    cfg = settings or get_settings()
    provider = (cfg.vector_store_provider or "chroma").strip().lower()

    if provider == "chroma":
        return ChromaVectorStore(settings=cfg)
    if provider == "qdrant":
        return QdrantVectorStore(settings=cfg)

    raise VectorStoreConfigurationError(
        f"Unsupported vector store provider: '{cfg.vector_store_provider}'. "
        "Supported providers: 'chroma', 'qdrant'."
    )
