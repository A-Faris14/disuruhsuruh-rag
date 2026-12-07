"""Automated tests for vector store abstraction, factory, and QdrantVectorStore."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.embeddings.models import EmbeddingMetadata
from disuruhsuruh_rag.indexing.pipeline import IndexingPipelineError, index_knowledge_base
from disuruhsuruh_rag.retrieval.engine import RetrievalEngine
from disuruhsuruh_rag.retrieval.models import CollectionNotFoundError, EmptyCollectionError
from disuruhsuruh_rag.vector_store import (
    BaseVectorStore,
    ChromaVectorStore,
    CollectionConfigurationError,
    QdrantVectorStore,
    VectorDimensionMismatchError,
    VectorStoreConfigurationError,
    VectorStoreError,
    VectorStoreInsertionError,
    create_vector_store,
    generate_collection_name,
)


class MockEmbeddingProvider:
    """Deterministic mock embedding provider for Qdrant and factory tests."""

    def __init__(self, provider_name="gemini", model_name="gemini-embedding-001", dimensions=8):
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
        return [[0.1 * ((i % 5) + 1)] * self._dimensions for i, _ in enumerate(texts)]

    def embed_query(self, text):
        return [0.2] * self._dimensions


def _make_qdrant_collection_info(size: int = 8, distance: str = "Cosine", points_count: int = 3):
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=SimpleNamespace(size=size, distance=distance)
            )
        ),
        points_count=points_count,
    )


# ---------------------------------------------------------------------------
# 1. Configuration & Factory Tests
# ---------------------------------------------------------------------------
def test_default_vector_store_is_chroma(tmp_path):
    settings = Settings(_env_file=None, chroma_persist_directory=tmp_path / "chroma")
    assert settings.vector_store_provider == "chroma"
    store = create_vector_store(settings)
    assert isinstance(store, ChromaVectorStore)
    assert isinstance(store, BaseVectorStore)
    assert store.provider_name == "chroma"


def test_factory_selects_qdrant_when_configured():
    settings = Settings(
        _env_file=None,
        vector_store_provider="qdrant",
        qdrant_url="https://example.qdrant.io:6333",
        qdrant_api_key="test-qdrant-secret",
    )
    with patch("qdrant_client.QdrantClient") as mock_qclient:
        store = create_vector_store(settings)
        assert isinstance(store, QdrantVectorStore)
        assert isinstance(store, BaseVectorStore)
        assert store.provider_name == "qdrant"
        mock_qclient.assert_called_once_with(
            url="https://example.qdrant.io:6333",
            api_key="test-qdrant-secret",
        )


def test_qdrant_missing_credentials_raise_clear_configuration_error():
    s_no_url = Settings(
        _env_file=None,
        vector_store_provider="qdrant",
        qdrant_url="   ",
        qdrant_api_key="secret-should-not-leak",
    )
    with pytest.raises(VectorStoreConfigurationError, match="QDRANT_URL") as exc_url:
        create_vector_store(s_no_url)
    assert "secret-should-not-leak" not in str(exc_url.value)

    s_no_key = Settings(
        _env_file=None,
        vector_store_provider="qdrant",
        qdrant_url="https://example.qdrant.io:6333",
        qdrant_api_key="",
    )
    with pytest.raises(VectorStoreConfigurationError, match="QDRANT_API_KEY"):
        create_vector_store(s_no_key)


def test_factory_rejects_unknown_vector_store_provider():
    settings = Settings.model_construct(vector_store_provider="pinecone")
    with pytest.raises(VectorStoreConfigurationError, match="Unsupported vector store provider"):
        create_vector_store(settings)


# ---------------------------------------------------------------------------
# 2. Qdrant Collection Creation & Validation
# ---------------------------------------------------------------------------
def test_qdrant_ensure_collection_creates_with_cosine_and_dimensions():
    from qdrant_client import models as qmodels

    mock_client = MagicMock()
    mock_client.collection_exists.return_value = False
    mock_client.get_collection.return_value = _make_qdrant_collection_info(size=8, distance="Cosine", points_count=0)

    store = QdrantVectorStore(client=mock_client)
    emb = MockEmbeddingProvider(dimensions=8)
    info = store.ensure_collection(emb)

    expected_name = generate_collection_name("gemini", "gemini-embedding-001", 8)
    assert info.name == expected_name
    assert info.distance_metric == "cosine"
    assert info.record_count == 0
    mock_client.create_collection.assert_called_once()
    call_kwargs = mock_client.create_collection.call_args.kwargs
    assert call_kwargs["collection_name"] == expected_name
    assert call_kwargs["vectors_config"].size == 8
    assert call_kwargs["vectors_config"].distance == qmodels.Distance.COSINE


def test_qdrant_validate_collection_rejects_dimension_and_distance_mismatch():
    mock_client = MagicMock()
    store = QdrantVectorStore(client=mock_client)
    emb = MockEmbeddingProvider(dimensions=8)

    mock_client.get_collection.return_value = _make_qdrant_collection_info(size=16, distance="Cosine")
    with pytest.raises(VectorDimensionMismatchError, match="dimension mismatch"):
        store.validate_collection("col_test", emb)

    mock_client.get_collection.return_value = _make_qdrant_collection_info(size=8, distance="Dot")
    with pytest.raises(CollectionConfigurationError, match="incompatible distance metric"):
        store.validate_collection("col_test", emb)


# ---------------------------------------------------------------------------
# 3. Qdrant Upsert, Search, Ranking, Missing & Empty Collections
# ---------------------------------------------------------------------------
def test_qdrant_upsert_and_query_similar_preserves_ids_metadata_and_ranking():
    mock_client = MagicMock()
    store = QdrantVectorStore(client=mock_client)

    store.upsert_documents(
        collection_name="col_test",
        ids=["FAQ001", "FAQ002"],
        documents=["Teks FAQ 1", "Teks FAQ 2"],
        metadatas=[{"faq_id": "FAQ001", "category": "layanan"}, {"faq_id": "FAQ002", "category": "umum"}],
        embeddings=[[0.1] * 8, [0.2] * 8],
        expected_dimensions=8,
    )

    mock_client.upsert.assert_called_once()
    points = mock_client.upsert.call_args.kwargs["points"]
    assert len(points) == 2
    assert points[0].payload == {
        "document_id": "FAQ001",
        "document": "Teks FAQ 1",
        "metadata": {"faq_id": "FAQ001", "category": "layanan"},
    }
    assert points[0].vector == [0.1] * 8

    # Return points out of order to verify sorting by cosine_distance ascending
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="uuid-2",
                score=0.75,
                payload={"document_id": "FAQ002", "document": "Teks FAQ 2", "metadata": {"category": "umum"}},
            ),
            SimpleNamespace(
                id="uuid-1",
                score=0.92,
                payload={"document_id": "FAQ001", "document": "Teks FAQ 1", "metadata": {"category": "layanan"}},
            ),
        ]
    )

    matches = store.query_similar("col_test", [0.2] * 8, top_k=2)
    assert len(matches) == 2
    assert matches[0].id == "FAQ001"
    assert matches[0].similarity == pytest.approx(0.92)
    assert matches[0].cosine_distance == pytest.approx(0.08)
    assert matches[0].metadata == {"category": "layanan"}
    assert matches[1].id == "FAQ002"


def test_qdrant_retrieval_missing_and_empty_collection_errors():
    mock_client = MagicMock()
    store = QdrantVectorStore(client=mock_client)
    emb = MockEmbeddingProvider(dimensions=8)
    engine = RetrievalEngine(embedding_provider=emb, vector_store=store)

    mock_client.collection_exists.return_value = False
    with pytest.raises(CollectionNotFoundError):
        engine.retrieve("Apa saja layanan?")

    mock_client.collection_exists.return_value = True
    mock_client.get_collection.return_value = _make_qdrant_collection_info(size=8, distance="Cosine", points_count=0)
    mock_client.count.return_value = SimpleNamespace(count=0)
    with pytest.raises(EmptyCollectionError):
        engine.retrieve("Apa saja layanan?")


def test_qdrant_error_translation():
    mock_client = MagicMock()
    store = QdrantVectorStore(client=mock_client)

    mock_client.upsert.side_effect = RuntimeError("qdrant timeout")
    with pytest.raises(VectorStoreInsertionError, match="Failed to upsert records into Qdrant"):
        store.upsert_documents("col_test", ["FAQ001"], ["text"], [{}], [[0.1] * 8], expected_dimensions=8)

    mock_client.query_points.side_effect = RuntimeError("connection reset")
    with pytest.raises(VectorStoreError, match="Qdrant search query failed"):
        store.query_similar("col_test", [0.1] * 8, top_k=3)


# ---------------------------------------------------------------------------
# 4. Qdrant Force-Reindex Safety & Alias Promotion
# ---------------------------------------------------------------------------
def test_qdrant_force_reindex_uses_atomic_alias_promotion_and_cleans_old_collection():
    mock_client = MagicMock()
    store = QdrantVectorStore(client=mock_client)
    emb = MockEmbeddingProvider(dimensions=8)
    target_name = generate_collection_name("gemini", "gemini-embedding-001", 8)

    mock_client.collection_exists.return_value = False
    mock_client.get_collection.return_value = _make_qdrant_collection_info(size=8, distance="Cosine", points_count=9)
    mock_client.count.return_value = SimpleNamespace(count=9)
    mock_client.get_aliases.return_value = SimpleNamespace(
        aliases=[SimpleNamespace(alias_name=target_name, collection_name=f"{target_name}_tmp_old123")]
    )
    mock_client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=f"{target_name}_tmp_old123")]
    )

    result = index_knowledge_base(
        embedding_provider=emb,
        vector_store=store,
        batch_size=5,
        force_reindex=True,
    )

    assert result.success is True
    assert result.collection_name == target_name
    mock_client.update_collection_aliases.assert_called_once()
    op = mock_client.update_collection_aliases.call_args.kwargs["change_aliases_operations"][0]
    assert op.create_alias.alias_name == target_name
    assert "_tmp_" in op.create_alias.collection_name
    mock_client.delete_collection.assert_called_once_with(collection_name=f"{target_name}_tmp_old123")


def test_qdrant_force_reindex_failure_cleans_staging_without_touching_active_alias():
    mock_client = MagicMock()
    store = QdrantVectorStore(client=mock_client)
    emb = MockEmbeddingProvider(dimensions=8)

    mock_client.collection_exists.side_effect = [False, True]
    mock_client.upsert.side_effect = RuntimeError("qdrant write failure")
    mock_client.get_aliases.return_value = SimpleNamespace(aliases=[])

    with pytest.raises(IndexingPipelineError, match="Indexing interrupted"):
        index_knowledge_base(
            embedding_provider=emb,
            vector_store=store,
            batch_size=5,
            force_reindex=True,
        )

    mock_client.update_collection_aliases.assert_not_called()
    mock_client.delete_collection.assert_called_once()
