"""Backend-independent vector store protocol."""

from typing import Dict, List, Optional, Protocol, runtime_checkable

from disuruhsuruh_rag.embeddings.models import BaseEmbeddingProvider
from disuruhsuruh_rag.vector_store.models import CollectionInfo, VectorSearchMatch


@runtime_checkable
class BaseVectorStore(Protocol):
    """Common protocol for persistent/remote vector store backends."""

    @property
    def provider_name(self) -> str:
        """Identifier for the active vector store backend (e.g. 'chroma', 'qdrant')."""
        ...

    def resolve_collection_name(self, embedding_provider: BaseEmbeddingProvider) -> str:
        """Return the active logical collection or alias name for this backend."""
        ...

    def collection_exists(self, collection_name: str) -> bool:
        """Return True if the named collection exists and is accessible."""
        ...

    def ensure_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        force_reset: bool = False,
    ) -> CollectionInfo:
        """Get or create the target collection and validate compatibility."""
        ...

    def validate_collection(
        self,
        collection_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ) -> CollectionInfo:
        """Validate an existing collection's distance metric and vector dimensions."""
        ...

    def get_collection_count(self, collection_name: str) -> int:
        """Return the number of indexed records in the named collection."""
        ...

    def upsert_documents(
        self,
        collection_name: str,
        ids: List[str],
        documents: List[str],
        metadatas: Optional[List[Dict[str, object]]],
        embeddings: List[List[float]],
        expected_dimensions: Optional[int] = None,
    ) -> None:
        """Insert or update records with explicit embeddings in the named collection."""
        ...

    def query_similar(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int,
    ) -> List[VectorSearchMatch]:
        """Search for the top_k most similar documents using an explicit query vector."""
        ...

    def cleanup_collection(self, collection_name: str) -> None:
        """Safely delete a collection by name if it exists."""
        ...

    def prepare_rebuild_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        rebuild_tag: str,
    ) -> str:
        """Create and return the name of a staging collection for safe force-reindex."""
        ...

    def promote_rebuild_collection(
        self,
        temp_collection_name: str,
        target_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ) -> str:
        """Validate and promote a staging collection to become the active target collection."""
        ...

    def is_staging_safe_to_cleanup(
        self,
        temp_collection_name: str,
        target_name: str,
    ) -> bool:
        """Return True only when staging is confirmed inactive and safe to delete."""
        ...
