"""Comprehensive tests for ChromaDB vector store subsystem and collection naming."""

from pathlib import Path
from unittest.mock import MagicMock
import pytest
import chromadb

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.embeddings.models import BaseEmbeddingProvider, EmbeddingMetadata
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store.collection import (
    COSINE_DISTANCE_METRIC,
    MAX_COLLECTION_NAME_LENGTH,
    generate_collection_name,
    generate_temporary_collection_name,
    validate_collection_compatibility,
)
from disuruhsuruh_rag.vector_store.models import (
    CollectionConfigurationError,
    VectorDimensionMismatchError,
    VectorStoreError,
    VectorStoreInsertionError,
)


class MockEmbeddingProvider:
    """Deterministic mock provider for vector store testing."""

    def __init__(self, provider_name="mock_prov", model_name="mock_model", dimensions=128):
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
        return [[0.1] * self.dimensions for _ in texts]

    def embed_query(self, text):
        return [0.1] * self.dimensions


@pytest.fixture
def temp_chroma_dir(tmp_path: Path) -> Path:
    db_dir = tmp_path / "chromadb_test"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir


@pytest.fixture
def vector_store(temp_chroma_dir: Path) -> ChromaVectorStore:
    return ChromaVectorStore(persist_directory=temp_chroma_dir)


# ---------------------------------------------------------------------------
# 1. Persistent ChromaDB client initialization
# ---------------------------------------------------------------------------
def test_vector_store_initialization(temp_chroma_dir: Path):
    store = ChromaVectorStore(persist_directory=temp_chroma_dir)
    assert store.persist_directory == temp_chroma_dir
    assert store.client is not None
    assert hasattr(store.client, "get_or_create_collection")


# ---------------------------------------------------------------------------
# 2. Collection creation
# ---------------------------------------------------------------------------
def test_get_or_create_collection_creates_new(vector_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(provider_name="gemini", model_name="gemini-embedding-001", dimensions=3072)
    collection = vector_store.get_or_create_collection(provider)
    assert collection is not None
    assert "gemini" in collection.name
    assert "3072" in collection.name
    info = vector_store.get_collection_info(collection)
    assert info.record_count == 0
    assert info.distance_metric == COSINE_DISTANCE_METRIC


# ---------------------------------------------------------------------------
# 3. Existing collection reuse
# ---------------------------------------------------------------------------
def test_get_or_create_collection_reuses_existing(vector_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=64)
    c1 = vector_store.get_or_create_collection(provider)

    # Insert a record
    vector_store.upsert_records(
        collection=c1,
        ids=["TEST01"],
        documents=["Pertanyaan: Q\n\nJawaban: A"],
        metadatas=[{"faq_id": "TEST01", "category": "umum"}],
        embeddings=[[0.5] * 64],
    )
    assert c1.count() == 1

    # Re-obtain without force_reset
    c2 = vector_store.get_or_create_collection(provider, force_reset=False)
    assert c2.name == c1.name
    assert c2.count() == 1


# ---------------------------------------------------------------------------
# 4. Collection Naming Strategy & Collision Prevention Tests
# ---------------------------------------------------------------------------
def test_collection_naming_identical_configuration():
    """Identical configurations must produce identical collection names."""
    n1 = generate_collection_name("gemini", "gemini-embedding-001", 3072)
    n2 = generate_collection_name("gemini", "gemini-embedding-001", 3072)
    assert n1 == n2


def test_collection_naming_different_models():
    """Different models under the same provider must produce different names."""
    n1 = generate_collection_name("openai", "text-embedding-3-small", 1536)
    n2 = generate_collection_name("openai", "text-embedding-3-large", 1536)
    assert n1 != n2


def test_collection_naming_different_dimensions():
    """Different dimensions for the same model must produce different names."""
    n1 = generate_collection_name("openai", "text-embedding-3-small", 1536)
    n2 = generate_collection_name("openai", "text-embedding-3-small", 512)
    assert n1 != n2


def test_collection_naming_different_providers():
    """Different providers must produce different names."""
    n1 = generate_collection_name("gemini", "common-embedding-model", 1024)
    n2 = generate_collection_name("openai", "common-embedding-model", 1024)
    assert n1 != n2


def test_collection_naming_long_model_names_no_collision():
    """Long model names that require truncation must not collide due to hash suffix."""
    prefix_long = "super_long_enterprise_organization_embedding_model_v1_version_checkpoint_"
    name_a = generate_collection_name("provider", prefix_long + "alpha_999999", 1024)
    name_b = generate_collection_name("provider", prefix_long + "beta_888888", 1024)

    assert name_a != name_b
    assert len(name_a) <= 63
    assert len(name_b) <= 63


def test_collection_naming_satisfies_chromadb_constraints():
    """Every generated name must strictly adhere to ChromaDB naming rules."""
    import re
    test_cases = [
        ("gemini", "gemini-embedding-001", 3072),
        ("openai", "text-embedding-3-small", 1536),
        ("bge_m3", "BAAI/bge-m3", 1024),
        ("custom_provider", "a" * 100, 768),
        ("p", "m", 1),
    ]
    for prov, model, dim in test_cases:
        name = generate_collection_name(prov, model, dim)
        assert 3 <= len(name) <= 63, f"Invalid length: {len(name)} for {name}"
        assert re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$", name), f"Invalid pattern: {name}"
        assert ".." not in name


# ---------------------------------------------------------------------------
# 5. Temporary & Backup Collection Naming Hardening (Part 5.2 requirements)
# ---------------------------------------------------------------------------
def test_temporary_naming_from_63_character_target_name():
    """Temporary staging name derived from an already maximum 63-char target must stay <= 63 chars."""
    import re
    max_len_target = "a" * 63
    tmp_name = generate_temporary_collection_name(max_len_target, tag="rebuild123", purpose="tmp")

    assert len(tmp_name) <= 63
    assert len(tmp_name) >= 3
    assert re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$", tmp_name)
    assert "_tmp_rebuild123" in tmp_name


def test_backup_naming_from_63_character_target_name():
    """Backup name derived from an already maximum 63-char target must stay <= 63 chars."""
    import re
    max_len_target = "b" * 63
    bak_name = generate_temporary_collection_name(max_len_target, tag="backup999", purpose="bak")

    assert len(bak_name) <= 63
    assert len(bak_name) >= 3
    assert re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$", bak_name)
    assert "_bak_backup999" in bak_name


def test_temporary_names_uniqueness_across_rebuild_attempts():
    """Different rebuild tags must produce distinct temporary and backup collection names."""
    base = "disuruhsuruh_gemini_gemini_embedding_001_3072_8ecbff6b"
    t1 = generate_temporary_collection_name(base, tag="tag_one", purpose="tmp")
    t2 = generate_temporary_collection_name(base, tag="tag_two", purpose="tmp")
    assert t1 != t2


def test_temporary_naming_preserves_alphanumeric_boundaries():
    """Temporary name generation cleans odd trailing or leading characters properly."""
    raw_base = "___test___collection___"
    t = generate_temporary_collection_name(raw_base, tag="abc", purpose="tmp")
    assert t[0].isalnum()
    assert t[-1].isalnum()
    assert len(t) <= 63


def test_promotion_with_maximum_length_target_name(vector_store: ChromaVectorStore):
    """End-to-end promotion succeeds even when the active collection has max allowed length 63."""
    max_target_name = ("col_" + "x" * 60)[:63]  # exactly 63 chars
    provider = MockEmbeddingProvider(dimensions=8)

    # 1. Create an existing active collection with max name
    old_col = vector_store.client.create_collection(
        name=max_target_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    vector_store.upsert_records(old_col, ids=["OLD"], documents=["old"], metadatas=[{"id": "OLD"}], embeddings=[[0.1]*8])
    assert old_col.count() == 1

    # 2. Create temporary collection from this 63-char target
    temp_name = generate_temporary_collection_name(max_target_name, tag="12345", purpose="tmp")
    temp_col = vector_store.client.create_collection(
        name=temp_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    vector_store.upsert_records(temp_col, ids=["NEW"], documents=["new"], metadatas=[{"id": "NEW"}], embeddings=[[0.2]*8])
    assert temp_col.count() == 1

    # 3. Promote temporary collection to 63-char target
    promoted = vector_store.promote_temporary_collection(
        temp_collection=temp_col,
        target_name=max_target_name,
        expected_provider=provider,
    )

    assert promoted.name == max_target_name
    assert promoted.count() == 1
    assert promoted.get()["ids"] == ["NEW"]


def test_backup_cleanup_failure_does_not_fail_promotion(vector_store: ChromaVectorStore, monkeypatch):
    """If backup cleanup throws after successful promotion, the promoted collection remains valid."""
    target_name = "test_promo_backup_cleanup"
    provider = MockEmbeddingProvider(dimensions=8)

    old_col = vector_store.client.create_collection(name=target_name, metadata={"hnsw:space": "cosine"})
    vector_store.upsert_records(old_col, ids=["OLD"], documents=["old"], metadatas=[{"id": "OLD"}], embeddings=[[0.1]*8])

    temp_name = generate_temporary_collection_name(target_name, tag="temp1", purpose="tmp")
    temp_col = vector_store.client.create_collection(name=temp_name, metadata={"hnsw:space": "cosine"})
    vector_store.upsert_records(temp_col, ids=["NEW"], documents=["new"], metadatas=[{"id": "NEW"}], embeddings=[[0.2]*8])

    # Intercept client.delete_collection to simulate backup cleanup failure
    orig_delete = vector_store.client.delete_collection
    def mock_delete(name):
        if "_bak_" in name:
            raise RuntimeError("Simulated permission failure during backup deletion")
        return orig_delete(name)

    monkeypatch.setattr(vector_store.client, "delete_collection", mock_delete)

    # Promotion should succeed and not raise, but log a warning
    promoted = vector_store.promote_temporary_collection(
        temp_collection=temp_col,
        target_name=target_name,
        expected_provider=provider,
    )
    assert promoted.name == target_name
    assert promoted.count() == 1
    assert promoted.get()["ids"] == ["NEW"]


# ---------------------------------------------------------------------------
# 6. Cosine distance configuration
# ---------------------------------------------------------------------------
def test_cosine_distance_explicitly_configured(vector_store: ChromaVectorStore):
    provider = MockEmbeddingProvider()
    col = vector_store.get_or_create_collection(provider)
    meta = getattr(col, "metadata", {}) or {}
    assert meta.get("hnsw:space") == "cosine"


# ---------------------------------------------------------------------------
# 7. Explicit embedding insertion & Stored IDs, docs, metadata, embeddings
# ---------------------------------------------------------------------------
def test_explicit_embedding_upsert_and_retrieval(vector_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=4)
    col = vector_store.get_or_create_collection(provider)

    ids = ["FAQ001", "FAQ002"]
    docs = ["Doc 1 text", "Doc 2 text"]
    metas = [{"faq_id": "FAQ001", "version": 1}, {"faq_id": "FAQ002", "version": 2}]
    embeddings = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]

    vector_store.upsert_records(
        collection=col,
        ids=ids,
        documents=docs,
        metadatas=metas,
        embeddings=embeddings,
        expected_dimensions=4,
    )

    records = col.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    assert len(records["ids"]) == 2
    assert records["ids"] == ids
    assert records["documents"] == docs
    assert records["metadatas"] == metas
    assert records["embeddings"][0] == pytest.approx(embeddings[0])
    assert records["embeddings"][1] == pytest.approx(embeddings[1])


# ---------------------------------------------------------------------------
# 8. Record count inspection
# ---------------------------------------------------------------------------
def test_record_count_inspection(vector_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=4)
    col = vector_store.get_or_create_collection(provider)
    info_empty = vector_store.get_collection_info(col)
    assert info_empty.record_count == 0

    vector_store.upsert_records(
        collection=col,
        ids=["A", "B", "C"],
        documents=["1", "2", "3"],
        metadatas=[{"item": "A"}, {"item": "B"}, {"item": "C"}],
        embeddings=[[0.1] * 4 for _ in range(3)],
    )
    info_populated = vector_store.get_collection_info(col)
    assert info_populated.record_count == 3


# ---------------------------------------------------------------------------
# 9. Collection isolation between different embedding configurations
# ---------------------------------------------------------------------------
def test_collection_isolation_between_providers(vector_store: ChromaVectorStore):
    p_gemini = MockEmbeddingProvider(provider_name="gemini", model_name="gemini-embedding-001", dimensions=3072)
    p_openai = MockEmbeddingProvider(provider_name="openai", model_name="text-embedding-3-small", dimensions=1536)

    col_gemini = vector_store.get_or_create_collection(p_gemini)
    col_openai = vector_store.get_or_create_collection(p_openai)

    assert col_gemini.name != col_openai.name

    vector_store.upsert_records(
        collection=col_gemini,
        ids=["GEMINI_DOC"],
        documents=["text"],
        metadatas=[{"source": "gemini"}],
        embeddings=[[0.1] * 3072],
    )

    assert col_gemini.count() == 1
    assert col_openai.count() == 0


# ---------------------------------------------------------------------------
# 10. Collection dimension mismatch handling
# ---------------------------------------------------------------------------
def test_vector_dimension_mismatch_raises_error(vector_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=128)
    col = vector_store.get_or_create_collection(provider)

    bad_vector = [[0.1] * 64]  # 64 instead of 128
    with pytest.raises(VectorDimensionMismatchError) as excinfo:
        vector_store.upsert_records(
            collection=col,
            ids=["BAD_VEC"],
            documents=["doc"],
            metadatas=[{"tag": "bad"}],
            embeddings=bad_vector,
            expected_dimensions=128,
        )
    assert "dimension mismatch" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 11. Force reset behavior & 12. Preservation of unrelated collections
# ---------------------------------------------------------------------------
def test_force_reset_and_unrelated_collection_preservation(vector_store: ChromaVectorStore):
    p_active = MockEmbeddingProvider(provider_name="gemini", model_name="gemini-embedding-001", dimensions=3072)
    p_other = MockEmbeddingProvider(provider_name="openai", model_name="text-embedding-3-small", dimensions=1536)

    col_active = vector_store.get_or_create_collection(p_active)
    col_other = vector_store.get_or_create_collection(p_other)

    vector_store.upsert_records(col_active, ids=["A1"], documents=["doc"], metadatas=[{"id": "A1"}], embeddings=[[0.1] * 3072])
    vector_store.upsert_records(col_other, ids=["O1"], documents=["doc"], metadatas=[{"id": "O1"}], embeddings=[[0.2] * 1536])

    assert col_active.count() == 1
    assert col_other.count() == 1

    # Force reset active collection only
    col_active_reset = vector_store.get_or_create_collection(p_active, force_reset=True)

    assert col_active_reset.count() == 0
    # Other collection must remain intact
    assert col_other.count() == 1
