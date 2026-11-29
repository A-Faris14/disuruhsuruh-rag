"""Modular, provider-independent retrieval engine querying ChromaDB using semantic similarity."""

import logging
import time
from typing import List, Optional

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider
from disuruhsuruh_rag.embeddings.models import (
    BaseEmbeddingProvider,
    EmbeddingError,
)
from disuruhsuruh_rag.retrieval.models import (
    CollectionNotFoundError,
    EmptyCollectionError,
    InvalidQueryError,
    InvalidTopKError,
    RetrievalDimensionMismatchError,
    RetrievalError,
    RetrievalResponse,
    RetrievedDocument,
)
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store.collection import (
    COSINE_DISTANCE_METRIC,
    generate_collection_name,
    validate_collection_compatibility,
)
from disuruhsuruh_rag.vector_store.models import VectorStoreError

logger = logging.getLogger(__name__)


class RetrievalEngine:
    """Retrieves the most relevant FAQ documents from ChromaDB via semantic similarity."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        vector_store: Optional[ChromaVectorStore] = None,
    ):
        self._settings = settings or get_settings()

        try:
            self._provider = embedding_provider or create_embedding_provider(self._settings)
        except Exception as e:
            raise RetrievalError(f"Failed to initialize embedding provider: {e}") from e

        try:
            self._store = vector_store or ChromaVectorStore(settings=self._settings)
        except Exception as e:
            raise RetrievalError(f"Failed to initialize ChromaVectorStore: {e}") from e

    @property
    def provider(self) -> BaseEmbeddingProvider:
        """The active embedding provider."""
        return self._provider

    @property
    def vector_store(self) -> ChromaVectorStore:
        """The underlying ChromaVectorStore."""
        return self._store

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> RetrievalResponse:
        """Retrieve the most relevant documents for a user query.

        Args:
            query: Non-empty user query string.
            top_k: Number of nearest documents to return (defaults to settings.retrieval_top_k).

        Returns:
            Structured RetrievalResponse with documents ordered from most to least relevant.

        Raises:
            InvalidQueryError: If query is empty or whitespace only.
            InvalidTopKError: If top_k is zero, negative, or invalid.
            CollectionNotFoundError: If the expected collection has not been indexed yet.
            EmptyCollectionError: If the collection exists but contains zero documents.
            RetrievalDimensionMismatchError: If query embedding dimensions mismatch collection.
            RetrievalError: If query embedding or ChromaDB search fails.
        """
        start_time = time.perf_counter()

        # 1. Validate query
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("Query must be a non-empty string.")
        cleaned_query = query.strip()

        # 2. Validate top_k
        resolved_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        if not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise InvalidTopKError(
                f"top_k must be a positive integer (>= 1), got {resolved_top_k!r}."
            )

        # 3. Resolve target collection name
        target_collection_name = generate_collection_name(
            provider_name=self._provider.provider_name,
            model_name=self._provider.model_name,
            dimensions=self._provider.dimensions,
        )

        # 4. Check collection existence without silently creating an empty one
        try:
            existing_names = [c.name for c in self._store.client.list_collections()]
        except Exception as e:
            raise RetrievalError(f"Failed to inspect ChromaDB collections: {e}") from e

        if target_collection_name not in existing_names:
            raise CollectionNotFoundError(
                f"Collection '{target_collection_name}' not found in ChromaDB. "
                "Ensure the knowledge base has been indexed for this embedding configuration."
            )

        try:
            collection = self._store.client.get_collection(name=target_collection_name)
        except Exception as e:
            raise RetrievalError(f"Failed to access collection '{target_collection_name}': {e}") from e

        # Validate collection compatibility (metric and dimension metadata)
        validate_collection_compatibility(
            collection=collection,
            expected_dimensions=self._provider.dimensions,
            expected_metric=COSINE_DISTANCE_METRIC,
        )

        # 5. Check if collection is empty
        total_records = collection.count()
        if total_records == 0:
            raise EmptyCollectionError(
                f"Collection '{target_collection_name}' exists but contains zero documents."
            )

        # Clamp query limit to available records in ChromaDB
        n_results = min(resolved_top_k, total_records)

        # 6. Generate query embedding
        try:
            query_vector = self._provider.embed_query(cleaned_query)
        except EmbeddingError as e:
            raise RetrievalError(f"Embedding generation failed for query: {e}") from e
        except Exception as e:
            raise RetrievalError(f"Unexpected error during query embedding: {e}") from e

        # 7. Validate query embedding dimension against expected dimension
        if len(query_vector) != self._provider.dimensions:
            raise RetrievalDimensionMismatchError(
                f"Query vector dimension mismatch: expected {self._provider.dimensions}, "
                f"got {len(query_vector)}."
            )

        # 8. Query ChromaDB using explicit query embeddings
        try:
            raw_results = collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            raise RetrievalError(f"ChromaDB search query failed: {e}") from e

        # 9. Parse and structure retrieved documents
        retrieved_docs: List[RetrievedDocument] = []

        ids_list = raw_results.get("ids", [[]])[0]
        docs_list = raw_results.get("documents", [[]])[0]
        metas_list = raw_results.get("metadatas", [[]])[0]
        dists_list = raw_results.get("distances", [[]])[0]

        for idx, (doc_id, text, meta, dist) in enumerate(
            zip(ids_list, docs_list, metas_list, dists_list)
        ):
            # Safe cosine similarity conversion
            dist_float = float(dist)
            # ChromaDB cosine distance range: [0.0, 2.0]
            # similarity = 1.0 - distance
            similarity = round(1.0 - dist_float, 6)

            # Clean metadata (remove internal placeholder tags if present)
            cleaned_meta = {}
            if isinstance(meta, dict):
                cleaned_meta = {k: v for k, v in meta.items() if k != "_placeholder"}

            retrieved_docs.append(
                RetrievedDocument(
                    id=doc_id,
                    text=text,
                    metadata=cleaned_meta,
                    cosine_distance=round(dist_float, 6),
                    similarity=similarity,
                    rank=idx + 1,
                )
            )

        # ChromaDB query returns nearest neighbors in ascending distance (descending similarity)
        # Ensure strict sort by similarity descending / distance ascending
        retrieved_docs.sort(key=lambda d: d.cosine_distance)
        for rank_idx, doc in enumerate(retrieved_docs):
            doc.rank = rank_idx + 1

        elapsed = time.perf_counter() - start_time

        return RetrievalResponse(
            query=cleaned_query,
            collection_name=target_collection_name,
            embedding_provider=self._provider.provider_name,
            embedding_model=self._provider.model_name,
            embedding_dimensions=self._provider.dimensions,
            requested_top_k=resolved_top_k,
            retrieved_count=len(retrieved_docs),
            documents=retrieved_docs,
            duration_seconds=round(elapsed, 4),
        )
