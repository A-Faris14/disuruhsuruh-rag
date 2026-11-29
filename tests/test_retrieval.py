"""Comprehensive test suite for the retrieval subsystem."""

import math
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.embeddings.models import EmbeddingMetadata
from disuruhsuruh_rag.indexing.pipeline import index_knowledge_base
from disuruhsuruh_rag.retrieval.engine import RetrievalEngine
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
from disuruhsuruh_rag.vector_store.collection import generate_collection_name


class MockEmbeddingProvider:
    """Deterministic mock provider for retrieval tests."""

    def __init__(self, provider_name="gemini", model_name="gemini-embedding-001", dimensions=64):
        self._provider_name = provider_name
        self._model_name = model_name
        self._dimensions = dimensions

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def get_info(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(
            provider_name=self.provider_name,
            model_name=self.model_name,
            dimensions=self.dimensions,
        )

    def embed_documents(self, texts):
        # Deterministic unit vector representations
        vectors = []
        for t in texts:
            val = float((len(t) % 50) + 1)
            vec = [val] * self.dimensions
            # normalize
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors

    def embed_query(self, text):
        val = float((len(text) % 50) + 1)
        vec = [val] * self.dimensions
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]


@pytest.fixture
def temp_chroma_store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(persist_directory=tmp_path / "chromadb_retrieval_test")


@pytest.fixture
def indexed_engine(temp_chroma_store: ChromaVectorStore) -> RetrievalEngine:
    """Fixture providing a RetrievalEngine connected to a store with indexed temporary FAQ dataset."""
    provider = MockEmbeddingProvider(provider_name="gemini", dimensions=64)
    # Index real temporary dataset into this temp store
    index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        batch_size=8,
    )
    return RetrievalEngine(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
    )


# ---------------------------------------------------------------------------
# 1. Query Processing Tests
# ---------------------------------------------------------------------------
def test_valid_query(indexed_engine: RetrievalEngine):
    response = indexed_engine.retrieve("Apa itu Disuruhsuruh?", top_k=3)
    assert isinstance(response, RetrievalResponse)
    assert response.query == "Apa itu Disuruhsuruh?"
    assert len(response.documents) == 3
    assert response.retrieved_count == 3
    assert response.requested_top_k == 3
    assert response.embedding_provider == "gemini"
    assert response.embedding_dimensions == 64
    assert response.duration_seconds > 0.0


def test_empty_query_rejected(indexed_engine: RetrievalEngine):
    with pytest.raises(InvalidQueryError) as excinfo:
        indexed_engine.retrieve("")
    assert "non-empty string" in str(excinfo.value)


def test_whitespace_only_query_rejected(indexed_engine: RetrievalEngine):
    with pytest.raises(InvalidQueryError) as excinfo:
        indexed_engine.retrieve("   \t\n  ")
    assert "non-empty string" in str(excinfo.value)


@pytest.mark.parametrize("invalid_k", [0, -1, -5, "three", None if False else 0])
def test_invalid_top_k_rejected(indexed_engine: RetrievalEngine, invalid_k):
    with pytest.raises(InvalidTopKError) as excinfo:
        indexed_engine.retrieve("Layanan apa?", top_k=invalid_k)
    assert "top_k must be a positive integer" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 2. Retrieval Behavior & Ordering Tests
# ---------------------------------------------------------------------------
def test_retrieval_top_k_behavior(indexed_engine: RetrievalEngine):
    res_k1 = indexed_engine.retrieve("Info kurir", top_k=1)
    assert len(res_k1.documents) == 1

    res_k5 = indexed_engine.retrieve("Info kurir", top_k=5)
    assert len(res_k5.documents) == 5


def test_retrieval_clamping_to_available_records(indexed_engine: RetrievalEngine):
    # Total temporary FAQ count is 9. Requesting 50 should cleanly return 9.
    res = indexed_engine.retrieve("Layanan umum", top_k=50)
    assert res.requested_top_k == 50
    assert res.retrieved_count == 9
    assert len(res.documents) == 9


def test_correct_relevance_ordering_and_rank(indexed_engine: RetrievalEngine):
    response = indexed_engine.retrieve("Layanan pesan antar", top_k=5)
    docs = response.documents

    for i in range(len(docs) - 1):
        # Distance must be non-decreasing (nearest first)
        assert docs[i].cosine_distance <= docs[i + 1].cosine_distance
        # Similarity must be non-increasing (highest first)
        assert docs[i].similarity >= docs[i + 1].similarity
        # Ranks must be consecutive starting at 1
        assert docs[i].rank == i + 1

    assert docs[-1].rank == len(docs)


def test_document_fields_and_metadata_mapping(indexed_engine: RetrievalEngine):
    response = indexed_engine.retrieve("Cara pesan antar barang?", top_k=2)
    doc = response.documents[0]

    assert isinstance(doc, RetrievedDocument)
    assert doc.id.startswith("FAQ")
    assert "Pertanyaan:" in doc.text
    assert "Jawaban:" in doc.text
    assert isinstance(doc.metadata, dict)
    assert "category" in doc.metadata
    assert "faq_id" in doc.metadata
    assert "source" in doc.metadata


def test_cosine_distance_and_similarity_semantics(indexed_engine: RetrievalEngine):
    response = indexed_engine.retrieve("Pertanyaan uji", top_k=3)
    for doc in response.documents:
        # Distance and similarity must be distinct fields
        assert hasattr(doc, "cosine_distance")
        assert hasattr(doc, "similarity")
        # similarity = 1 - distance
        expected_sim = round(1.0 - doc.cosine_distance, 6)
        assert doc.similarity == pytest.approx(expected_sim, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. Embedding Consistency & Collection Isolation Tests
# ---------------------------------------------------------------------------
def test_retrieval_routes_to_correct_provider_collection(temp_chroma_store: ChromaVectorStore):
    p_gemini = MockEmbeddingProvider(provider_name="gemini", model_name="gemini-embedding-001", dimensions=3072)
    p_openai = MockEmbeddingProvider(provider_name="openai", model_name="text-embedding-3-small", dimensions=1536)

    # Index both collections
    index_knowledge_base(embedding_provider=p_gemini, vector_store=temp_chroma_store)
    index_knowledge_base(embedding_provider=p_openai, vector_store=temp_chroma_store)

    engine_gemini = RetrievalEngine(embedding_provider=p_gemini, vector_store=temp_chroma_store)
    engine_openai = RetrievalEngine(embedding_provider=p_openai, vector_store=temp_chroma_store)

    res_gemini = engine_gemini.retrieve("Tanya gemini")
    res_openai = engine_openai.retrieve("Tanya openai")

    assert "gemini" in res_gemini.collection_name
    assert "3072" in res_gemini.collection_name
    assert "openai" in res_openai.collection_name
    assert "1536" in res_openai.collection_name
    assert res_gemini.collection_name != res_openai.collection_name


def test_missing_collection_raises_collection_not_found(temp_chroma_store: ChromaVectorStore):
    # Unindexed provider
    unindexed_provider = MockEmbeddingProvider(provider_name="bge_m3", model_name="BAAI/bge-m3", dimensions=1024)
    engine = RetrievalEngine(embedding_provider=unindexed_provider, vector_store=temp_chroma_store)

    with pytest.raises(CollectionNotFoundError) as excinfo:
        engine.retrieve("Query?")
    assert "not found in ChromaDB" in str(excinfo.value)

    # Verify engine DID NOT silently create an empty collection
    names = [c.name for c in temp_chroma_store.client.list_collections()]
    expected_name = generate_collection_name("bge_m3", "BAAI/bge-m3", 1024)
    assert expected_name not in names


def test_empty_collection_raises_empty_collection_error(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=32)
    # Explicitly create an empty collection
    col_name = generate_collection_name(provider.provider_name, provider.model_name, provider.dimensions)
    temp_chroma_store.client.create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine", "embedding_dimensions": 32},
    )

    engine = RetrievalEngine(embedding_provider=provider, vector_store=temp_chroma_store)
    with pytest.raises(EmptyCollectionError) as excinfo:
        engine.retrieve("Query?")
    assert "contains zero documents" in str(excinfo.value)


def test_query_embedding_dimension_mismatch_raises_error(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=64)
    index_knowledge_base(embedding_provider=provider, vector_store=temp_chroma_store)

    # Now simulate provider returning 32-dim vector instead of configured 64
    provider.embed_query = MagicMock(return_value=[0.1] * 32)
    engine = RetrievalEngine(embedding_provider=provider, vector_store=temp_chroma_store)

    with pytest.raises(RetrievalDimensionMismatchError) as excinfo:
        engine.retrieve("Query?")
    assert "dimension mismatch" in str(excinfo.value)


def test_embedding_provider_failure_wrapped(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=64)
    index_knowledge_base(embedding_provider=provider, vector_store=temp_chroma_store)

    provider.embed_query = MagicMock(side_effect=RuntimeError("API quota exhausted"))
    engine = RetrievalEngine(embedding_provider=provider, vector_store=temp_chroma_store)

    with pytest.raises(RetrievalError) as excinfo:
        engine.retrieve("Query?")
    assert "API quota exhausted" in str(excinfo.value)
