"""Knowledge base indexing pipeline orchestrating KB, Document Processing, Embeddings, and ChromaDB."""

import logging
import time
import uuid
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Union

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.document_processing.models import ProcessedDocument
from disuruhsuruh_rag.document_processing.processor import (
    process_faq_entries,
    process_knowledge_documents,
)
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider
from disuruhsuruh_rag.embeddings.models import (
    BaseEmbeddingProvider,
    EmbeddingError,
)
from disuruhsuruh_rag.indexing.models import IndexingResult
from disuruhsuruh_rag.knowledge_base.loader import (
    load_knowledge_base,
    load_knowledge_documents,
    load_knowledge_documents_from_paths,
)
from disuruhsuruh_rag.vector_store.base import BaseVectorStore
from disuruhsuruh_rag.vector_store import collection as collection_module
from disuruhsuruh_rag.vector_store.factory import create_vector_store
from disuruhsuruh_rag.vector_store.models import VectorStoreError

logger = logging.getLogger(__name__)

DEFAULT_INDEXING_BATCH_SIZE = 16


class IndexingPipelineError(Exception):
    """Raised when an indexing pipeline operation fails."""
    pass


def index_knowledge_base(
    settings: Optional[Settings] = None,
    embedding_provider: Optional[BaseEmbeddingProvider] = None,
    vector_store: Optional[BaseVectorStore] = None,
    batch_size: int = DEFAULT_INDEXING_BATCH_SIZE,
    force_reindex: bool = False,
    kb_format: Optional[Literal["faq", "document"]] = None,
    knowledge_base_path: Optional[Union[Path, str]] = None,
    knowledge_base_paths: Optional[Sequence[Union[Path, str]]] = None,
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

    resolved_format = kb_format if kb_format is not None else cfg.knowledge_base_format
    if resolved_format not in ("faq", "document"):
        raise IndexingPipelineError(
            f"Unsupported knowledge base format: {resolved_format!r}. Expected 'faq' or 'document'."
        )

    if knowledge_base_path is not None and knowledge_base_paths is not None:
        raise IndexingPipelineError(
            "Conflicting path arguments: provide either 'knowledge_base_path' or "
            "'knowledge_base_paths', not both."
        )

    if knowledge_base_paths is not None:
        if isinstance(knowledge_base_paths, (str, Path)):
            raise IndexingPipelineError(
                "'knowledge_base_paths' must be a sequence of paths, not a single string or Path."
            )
        if len(knowledge_base_paths) == 0:
            raise IndexingPipelineError("knowledge_base_paths cannot be empty.")
        if resolved_format == "faq" and len(knowledge_base_paths) > 1:
            raise IndexingPipelineError(
                "Multiple knowledge base paths are not supported for 'faq' format. "
                "Use a single path for 'faq' or switch to 'document' format."
            )
        resolved_paths: Optional[Sequence[Union[Path, str]]] = list(knowledge_base_paths)
        resolved_path = Path(resolved_paths[0])
    else:
        resolved_paths = None
        resolved_path = (
            Path(knowledge_base_path)
            if knowledge_base_path is not None
            else Path(cfg.knowledge_base_path)
        )

    # 1. Initialize dependencies
    try:
        provider = embedding_provider or create_embedding_provider(cfg)
    except Exception as e:
        raise IndexingPipelineError(f"Failed to initialize embedding provider: {e}") from e

    try:
        store = vector_store or create_vector_store(cfg)
    except Exception as e:
        raise IndexingPipelineError(f"Failed to initialize vector store: {e}") from e

    # 2. Load and process Knowledge Base strictly before any vector store mutation
    faq_entries_count: Optional[int] = None
    if resolved_format == "faq":
        try:
            faq_entries, warnings = load_knowledge_base(path=resolved_path, settings=cfg)
        except Exception as e:
            raise IndexingPipelineError(f"Failed to load knowledge base: {e}") from e

        if not faq_entries:
            raise IndexingPipelineError("Knowledge base is empty. Nothing to index.")

        try:
            documents: List[ProcessedDocument] = process_faq_entries(faq_entries)
        except Exception as e:
            raise IndexingPipelineError(f"Document processing failed: {e}") from e

        faq_entries_count = len(faq_entries)
    else:
        try:
            if resolved_paths is not None:
                kb_docs = load_knowledge_documents_from_paths(resolved_paths)
            else:
                kb_docs = load_knowledge_documents(path=resolved_path)
        except Exception as e:
            raise IndexingPipelineError(f"Failed to load knowledge documents: {e}") from e

        if not kb_docs:
            raise IndexingPipelineError("Knowledge base is empty. Nothing to index.")

        try:
            documents = process_knowledge_documents(kb_docs)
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

    temp_collection_name: Optional[str] = None
    if force_reindex:
        # Create a temporary staging collection for safe rebuild
        rebuild_tag = uuid.uuid4().hex[:8]
        try:
            working_collection_name = store.prepare_rebuild_collection(
                embedding_provider=provider,
                rebuild_tag=rebuild_tag,
            )
            temp_collection_name = working_collection_name
        except Exception as e:
            raise IndexingPipelineError(f"Failed to initialize temporary rebuild collection: {e}") from e
    else:
        # Normal indexing: obtain or create the active collection directly
        try:
            col_info = store.ensure_collection(
                embedding_provider=provider,
                force_reset=False,
            )
            working_collection_name = col_info.name
        except Exception as e:
            raise IndexingPipelineError(f"Failed to prepare collection in vector store: {e}") from e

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

            # Explicit vector upsert into vector store
            store.upsert_documents(
                collection_name=working_collection_name,
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metadatas,
                embeddings=batch_vectors,
                expected_dimensions=provider.dimensions,
            )

            total_indexed += len(batch)
            logger.info(f"Indexed batch [{total_indexed}/{total_docs}] records into '{working_collection_name}'")

    except Exception as e:
        elapsed = time.perf_counter() - start_time
        # In force_reindex mode, clean up the failed temporary collection so no orphan remains
        if temp_collection_name is not None:
            store.cleanup_collection(temp_collection_name)
        raise IndexingPipelineError(f"Indexing interrupted at {total_indexed}/{total_docs}: {e}") from e

    # 6. For force_reindex: Validate the temporary collection before promoting
    final_collection_name = working_collection_name
    if force_reindex and temp_collection_name is not None:
        try:
            # Validation 1: Record count check
            actual_count = store.get_collection_count(temp_collection_name)
            if actual_count != total_docs:
                raise IndexingPipelineError(
                    f"Validation failed on temporary collection: expected {total_docs} records, got {actual_count}."
                )

            # Validation 2: Embedding dimensions and distance metric check
            store.validate_collection(
                collection_name=temp_collection_name,
                embedding_provider=provider,
            )

            # Promotion: safely promote temp collection to active target name
            final_collection_name = store.promote_rebuild_collection(
                temp_collection_name=temp_collection_name,
                target_name=target_collection_name,
                embedding_provider=provider,
            )

        except Exception as e:
            elapsed = time.perf_counter() - start_time
            # Cleanup failed temp collection to prevent clutter; existing active collection was untouched
            store.cleanup_collection(temp_collection_name)
            raise IndexingPipelineError(f"Safe force re-index validation/promotion failed: {e}") from e

    elapsed = time.perf_counter() - start_time

    return IndexingResult(
        collection_name=final_collection_name,
        embedding_provider=provider.provider_name,
        embedding_model=provider.model_name,
        embedding_dimensions=provider.dimensions,
        faq_entries_count=faq_entries_count,
        documents_count=len(documents),
        indexed_records_count=total_indexed,
        batch_size=batch_size,
        force_reindex=force_reindex,
        success=True,
        duration_seconds=round(elapsed, 4),
        error_message=None,
    )
