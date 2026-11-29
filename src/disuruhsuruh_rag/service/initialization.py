"""Shared initialization flow connecting modular RAG subsystems for any interface (CLI, API, etc.)."""

import logging
from typing import Optional

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider
from disuruhsuruh_rag.embeddings.models import BaseEmbeddingProvider
from disuruhsuruh_rag.llm.factory import create_llm_provider
from disuruhsuruh_rag.llm.models import BaseLLMProvider
from disuruhsuruh_rag.rag.pipeline import RAGPipeline
from disuruhsuruh_rag.retrieval.engine import RetrievalEngine
from disuruhsuruh_rag.service.exceptions import CollectionNotIndexedError
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store.collection import generate_collection_name

logger = logging.getLogger(__name__)


def verify_knowledge_base_indexed(
    vector_store: ChromaVectorStore,
    embedding_provider: BaseEmbeddingProvider,
) -> str:
    """Verify that the required ChromaDB collection exists and contains indexed documents.

    Args:
        vector_store: Instantiated ChromaVectorStore.
        embedding_provider: Active embedding provider.

    Returns:
        The target collection name.

    Raises:
        CollectionNotIndexedError: If the collection does not exist or has zero records.
    """
    target_name = generate_collection_name(
        provider_name=embedding_provider.provider_name,
        model_name=embedding_provider.model_name,
        dimensions=embedding_provider.dimensions,
    )

    try:
        existing_names = [c.name for c in vector_store.client.list_collections()]
    except Exception as e:
        logger.error("Failed to list ChromaDB collections: %s", e)
        raise

    if target_name not in existing_names:
        raise CollectionNotIndexedError(
            f"Pangkalan pengetahuan belum diindeks untuk penyedia embedding '{embedding_provider.provider_name}'. "
            f"Koleksi '{target_name}' tidak ditemukan di ChromaDB.\n"
            f"Silakan lakukan pengindeksan terlebih dahulu dengan perintah:\n"
            f"  python -m disuruhsuruh_rag.cli --index"
        )

    collection = vector_store.client.get_collection(name=target_name)
    if collection.count() == 0:
        raise CollectionNotIndexedError(
            f"Koleksi pangkalan pengetahuan '{target_name}' kosong (0 dokumen).\n"
            f"Silakan lakukan pengindeksan terlebih dahulu dengan perintah:\n"
            f"  python -m disuruhsuruh_rag.cli --index"
        )

    return target_name


def initialize_rag_pipeline(
    settings: Optional[Settings] = None,
    embedding_provider: Optional[BaseEmbeddingProvider] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    llm_provider: Optional[BaseLLMProvider] = None,
    check_collection: bool = True,
) -> RAGPipeline:
    """Initialize application components and construct RAGPipeline without automatic indexing.

    Workflow:
    1. Load application settings.
    2. Initialize the configured embedding provider.
    3. Initialize the vector store.
    4. Verify the knowledge-base collection exists (if check_collection=True).
    5. Initialize the retrieval engine.
    6. Initialize the configured LLM provider.
    7. Construct and return RAGPipeline.

    Args:
        settings: Optional Settings instance. Defaults to get_settings().
        embedding_provider: Optional injected BaseEmbeddingProvider.
        vector_store: Optional injected ChromaVectorStore.
        llm_provider: Optional injected BaseLLMProvider.
        check_collection: Whether to verify collection existence during startup.

    Returns:
        Configured RAGPipeline instance.

    Raises:
        CollectionNotIndexedError: If collection is missing or empty.
        EmbeddingConfigurationError: If embedding credentials/settings are invalid.
        LLMConfigurationError: If LLM credentials/settings are invalid.
        RetrievalError: If retrieval engine setup fails.
    """
    cfg = settings or get_settings()

    # 1. Embedding Provider
    active_emb_provider = embedding_provider or create_embedding_provider(cfg)

    # 2. Vector Store
    active_vector_store = vector_store or ChromaVectorStore(settings=cfg)

    # 3. Collection Preflight Check (Explicit requirement: do not auto-index)
    if check_collection:
        verify_knowledge_base_indexed(
            vector_store=active_vector_store,
            embedding_provider=active_emb_provider,
        )

    # 4. Retrieval Engine
    retrieval_engine = RetrievalEngine(
        settings=cfg,
        embedding_provider=active_emb_provider,
        vector_store=active_vector_store,
    )

    # 5. LLM Provider
    active_llm_provider = llm_provider or create_llm_provider(cfg)

    # 6. RAG Pipeline
    pipeline = RAGPipeline(
        settings=cfg,
        retrieval_engine=retrieval_engine,
        llm_provider=active_llm_provider,
    )

    return pipeline
