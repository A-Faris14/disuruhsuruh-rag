"""Knowledge base indexing pipeline orchestrating KB, Document Processing, Embeddings, and ChromaDB."""

import logging
import time
import uuid
from typing import List, Optional

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.document_processing.models import ProcessedDocument
from disuruhsuruh_rag.document_processing.processor import process_faq_entries
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider
from disuruhsuruh_rag.embeddings.models import (
    BaseEmbeddingProvider,
    EmbeddingError,
)
from disuruhsuruh_rag.indexing.models import IndexingResult
from disuruhsuruh_rag.knowledge_base.loader import load_knowledge_base
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store import collection as collection_module
from disuruhsuruh_rag.vector_store.models import VectorStoreError

logger = logging.getLogger(__name__)

DEFAULT_INDEXING_BATCH_SIZE = 16


class IndexingPipelineError(Exception):
    """Raised when an indexing pipeline operation fails."""
    pass


def index_knowledge_base(
    settings: Optional[Settings] = None,
    embedding_provider: Optional[BaseEmbeddingProvider] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    batch_size: int = DEFAULT_INDEXING_BATCH_SIZE,
    force_reindex: bool = False,
) -> IndexingResult:
    """Orchestrate end-to-end indexing of the knowledge base into ChromaDB.

    Workflow:
    1. Load FAQ entries via knowledge_base loader.
    2. Transform entries into ProcessedDocument objects via document_processing.
    3. Initialize or reuse embedding provider and ChromaVectorStore.
    4. Safe collection management:
       - If force_reindex=False: get or create active collection directly.
       - If force_reindex=True: build into a temporary rebuild collection, validate completely,
         then safely promote it to active, cleaning up temporary collections.
         If failure occurs before validation, original collection is preserved.
    5. Batch embed documents and upsert into ChromaDB with explicit vectors.
    6. Return a comprehensive IndexingResult.

    Args:
        settings: Optional Settings instance. Defaults to get_settings().
        embedding_provider: Optional BaseEmbeddingProvider. If None, created via factory.
        vector_store: Optional ChromaVectorStore. If None, created using settings.
        batch_size: Batch size for embedding and upsert operations (default: 16).
        force_reindex: If True, uses safe staged rebuild to eliminate stale records without risking data loss.

    Returns:
        Structured IndexingResult.

    Raises:
        IndexingPipelineError: If any stage fails.
    """
    start_time = time.perf_counter()
    cfg = settings or get_settings()

    if batch_size <= 0:
        raise IndexingPipelineError(f"batch_size must be a positive integer, got {batch_size}")

    # 1. Initialize dependencies
    try:
        provider = embedding_provider or create_embedding_provider(cfg)
    except Exception as e:
        raise IndexingPipelineError(f"Failed to initialize embedding provider: {e}") from e

    try:
        store = vector_store or ChromaVectorStore(settings=cfg)
    except Exception as e:
        raise IndexingPipelineError(f"Failed to initialize ChromaVectorStore: {e}") from e

    # 2. Load Knowledge Base
    try:
        faq_entries, warnings = load_knowledge_base(settings=cfg)
    except Exception as e:
        raise IndexingPipelineError(f"Failed to load knowledge base: {e}") from e

    if not faq_entries:
        raise IndexingPipelineError("Knowledge base is empty. Nothing to index.")

    # 3. Process Documents
    try:
        documents: List[ProcessedDocument] = process_faq_entries(faq_entries)
    except Exception as e:
        raise IndexingPipelineError(f"Document processing failed: {e}") from e

    if not documents:
        raise IndexingPipelineError("No documents were produced by document processing.")

    # 4. Determine target collection name and obtain working collection
    target_collection_name = collection_module.generate_collection_name(
        provider_name=provider.provider_name,
        model_name=provider.model_name,
        dimensions=provider.dimensions,
    )

    temp_collection = None
    if force_reindex:
        # Create a temporary staging collection for safe rebuild
        rebuild_tag = uuid.uuid4().hex[:8]
        try:
            working_collection = store.create_temporary_rebuild_collection(
                embedding_provider=provider,
                rebuild_tag=rebuild_tag,
            )
            temp_collection = working_collection
        except Exception as e:
            raise IndexingPipelineError(f"Failed to initialize temporary rebuild collection: {e}") from e
    else:
        # Normal indexing: obtain or create the active collection directly
        try:
            working_collection = store.get_or_create_collection(
                embedding_provider=provider,
                force_reset=False,
            )
        except Exception as e:
            raise IndexingPipelineError(f"Failed to prepare collection in ChromaDB: {e}") from e

    # 5. Batch embedding and upsert
    total_docs = len(documents)
    total_indexed = 0

    try:
        for i in range(0, total_docs, batch_size):
            batch = documents[i : i + batch_size]
            batch_texts = [doc.text for doc in batch]
            batch_ids = [doc.id for doc in batch]
            batch_metadatas = [doc.metadata for doc in batch]

            # Generate explicit embeddings
            batch_vectors = provider.embed_documents(batch_texts)

            if len(batch_vectors) != len(batch):
                raise IndexingPipelineError(
                    f"Embedding count mismatch in batch [{i}:{i+len(batch)}]: "
                    f"expected {len(batch)} vectors, got {len(batch_vectors)}."
                )

            # Explicit vector upsert into ChromaDB
            store.upsert_records(
                collection=working_collection,
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metadatas,
                embeddings=batch_vectors,
                expected_dimensions=provider.dimensions,
            )

            total_indexed += len(batch)
            logger.info(f"Indexed batch [{total_indexed}/{total_docs}] records into '{working_collection.name}'")

    except Exception as e:
        elapsed = time.perf_counter() - start_time
        # In force_reindex mode, clean up the failed temporary collection so no orphan remains
        if temp_collection is not None:
            store.cleanup_collection(temp_collection.name)
        raise IndexingPipelineError(f"Indexing interrupted at {total_indexed}/{total_docs}: {e}") from e

    # 6. For force_reindex: Validate the temporary collection before promoting
    final_collection = working_collection
    if force_reindex and temp_collection is not None:
        try:
            # Validation 1: Record count check
            actual_count = temp_collection.count()
            if actual_count != total_docs:
                raise IndexingPipelineError(
                    f"Validation failed on temporary collection: expected {total_docs} records, got {actual_count}."
                )

            # Validation 2: Embedding dimensions and distance metric check
            collection_module.validate_collection_compatibility(
                collection=temp_collection,
                expected_dimensions=provider.dimensions,
                expected_metric=collection_module.COSINE_DISTANCE_METRIC,
            )

            # Promotion: safely promote temp collection to active target name
            final_collection = store.promote_temporary_collection(
                temp_collection=temp_collection,
                target_name=target_collection_name,
                expected_provider=provider,
            )

        except Exception as e:
            elapsed = time.perf_counter() - start_time
            # Cleanup failed temp collection to prevent clutter; existing active collection was untouched
            store.cleanup_collection(temp_collection.name)
            raise IndexingPipelineError(f"Safe force re-index validation/promotion failed: {e}") from e

    elapsed = time.perf_counter() - start_time

    return IndexingResult(
        collection_name=final_collection.name,
        embedding_provider=provider.provider_name,
        embedding_model=provider.model_name,
        embedding_dimensions=provider.dimensions,
        faq_entries_count=len(faq_entries),
        documents_count=len(documents),
        indexed_records_count=total_indexed,
        batch_size=batch_size,
        force_reindex=force_reindex,
        success=True,
        duration_seconds=round(elapsed, 4),
        error_message=None,
    )
