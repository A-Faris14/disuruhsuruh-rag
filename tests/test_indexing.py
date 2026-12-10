"""Comprehensive tests for knowledge base indexing pipeline and safe rebuild."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.document_processing.models import ProcessedDocument
from disuruhsuruh_rag.embeddings.models import EmbeddingMetadata
from disuruhsuruh_rag.indexing.pipeline import (
    IndexingPipelineError,
    index_knowledge_base,
)
from disuruhsuruh_rag.indexing.models import IndexingResult
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore


class MockEmbeddingProvider:
    """Deterministic mock provider for indexing pipeline tests."""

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
        # Deterministic vector based on length of text to verify document-vector mapping
        return [[float(len(t) % 100)] * self.dimensions for t in texts]

    def embed_query(self, text):
        return [0.5] * self.dimensions


@pytest.fixture
def temp_chroma_store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(persist_directory=tmp_path / "chromadb_indexing_test")


# ---------------------------------------------------------------------------
# 1. End-to-end indexing using temporary FAQ dataset & Integration with Parts 2, 3, 4
# ---------------------------------------------------------------------------
def test_end_to_end_indexing(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(provider_name="gemini", dimensions=64)
    result = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        batch_size=4,
        force_reindex=False,
    )

    assert isinstance(result, IndexingResult)
    assert result.success is True
    assert result.faq_entries_count >= 9
    assert result.documents_count == result.faq_entries_count
    assert result.indexed_records_count == result.documents_count
    assert result.embedding_provider == "gemini"
    assert result.embedding_dimensions == 64
    assert result.batch_size == 4
    assert result.force_reindex is False
    assert result.duration_seconds > 0

    # Verify directly in ChromaDB
    col = temp_chroma_store.client.get_collection(result.collection_name)
    assert col.count() == result.indexed_records_count


# ---------------------------------------------------------------------------
# 2. One FAQ produces one indexed record & Correct document-to-embedding mapping
# ---------------------------------------------------------------------------
def test_one_faq_one_record_and_mapping(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=32)
    result = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        batch_size=8,
    )

    col = temp_chroma_store.client.get_collection(result.collection_name)
    records = col.get(include=["documents", "metadatas", "embeddings"])

    assert len(records["ids"]) == result.faq_entries_count
    # Verify every record ID begins with FAQ
    for record_id in records["ids"]:
        assert record_id.startswith("FAQ")

    # Verify embeddings match the mock formula (vector filled with len(text)%100)
    for doc_text, embedding in zip(records["documents"], records["embeddings"]):
        expected_val = float(len(doc_text) % 100)
        assert embedding[0] == pytest.approx(expected_val)


# ---------------------------------------------------------------------------
# 3. Batch processing & Final partial batch handling
# ---------------------------------------------------------------------------
def test_batch_processing_and_partial_batch(temp_chroma_store: ChromaVectorStore):
    # Total FAQs = 9. Batch size = 5. Batch 1: 5 items, Batch 2: 4 items (partial)
    provider = MockEmbeddingProvider(dimensions=16)
    result = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        batch_size=5,
    )

    assert result.success is True
    assert result.indexed_records_count == 9
    assert result.batch_size == 5


# ---------------------------------------------------------------------------
# 4. Repeated normal indexing does not create duplicate records
# ---------------------------------------------------------------------------
def test_repeated_indexing_no_duplicates(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=16)
    res1 = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        batch_size=16,
        force_reindex=False,
    )
    col = temp_chroma_store.client.get_collection(res1.collection_name)
    assert col.count() == 9

    # Re-index again with normal indexing
    res2 = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        batch_size=16,
        force_reindex=False,
    )
    assert col.count() == 9  # Still exactly 9, no duplicates
    assert res2.indexed_records_count == 9


# ---------------------------------------------------------------------------
# 5. Safe Force Re-indexing: Successful rebuild replaces contents and removes stale records
# ---------------------------------------------------------------------------
def test_safe_force_reindexing_success_removes_stale_records(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=16)
    res = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=False,
    )
    col = temp_chroma_store.client.get_collection(res.collection_name)

    # Manually insert a stale record that doesn't exist in the FAQ JSON
    temp_chroma_store.upsert_records(
        collection=col,
        ids=["FAQ_OBSOLETE_999"],
        documents=["Obsolete service doc"],
        metadatas=[{"faq_id": "FAQ_OBSOLETE_999"}],
        embeddings=[[0.9] * 16],
    )
    assert col.count() == 10

    # Safe force re-indexing: rebuilds in temporary collection and promotes to active
    res_force = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=True,
    )
    col_rebuilt = temp_chroma_store.client.get_collection(res_force.collection_name)
    assert col_rebuilt.count() == 9
    assert "FAQ_OBSOLETE_999" not in col_rebuilt.get()["ids"]

    # Verify no temporary collections remain
    all_names = [c.name for c in temp_chroma_store.client.list_collections()]
    assert not any("_tmp_" in name for name in all_names)


# ---------------------------------------------------------------------------
# 6. Safe Force Re-indexing: Embedding failure preserves old collection
# ---------------------------------------------------------------------------
def test_safe_force_reindexing_embedding_failure_preserves_old_collection(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=16)
    # First, populate normal collection with initial data
    res_initial = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=False,
    )
    col = temp_chroma_store.client.get_collection(res_initial.collection_name)
    assert col.count() == 9

    # Now attempt force_reindex with a provider that fails midway
    failing_provider = MockEmbeddingProvider(dimensions=16)
    failing_provider.embed_documents = MagicMock(side_effect=RuntimeError("Embedding API quota exhausted"))

    with pytest.raises(IndexingPipelineError) as excinfo:
        index_knowledge_base(
            embedding_provider=failing_provider,
            vector_store=temp_chroma_store,
            force_reindex=True,
        )
    assert "Embedding API quota exhausted" in str(excinfo.value)

    # CRITICAL CHECK: The original active collection must still exist and be intact with all 9 records!
    active_col = temp_chroma_store.client.get_collection(res_initial.collection_name)
    assert active_col.count() == 9

    # Temporary collection must have been cleaned up
    all_names = [c.name for c in temp_chroma_store.client.list_collections()]
    assert not any("_tmp_" in name for name in all_names)


# ---------------------------------------------------------------------------
# 7. Safe Force Re-indexing: Insertion failure preserves old collection
# ---------------------------------------------------------------------------
def test_safe_force_reindexing_insertion_failure_preserves_old_collection(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=16)
    res_initial = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=False,
    )
    col = temp_chroma_store.client.get_collection(res_initial.collection_name)
    assert col.count() == 9

    # Make upsert fail
    real_upsert = temp_chroma_store.upsert_records
    def failing_upsert(*args, **kwargs):
        raise RuntimeError("Simulated disk write failure")

    temp_chroma_store.upsert_records = failing_upsert

    with pytest.raises(IndexingPipelineError) as excinfo:
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=temp_chroma_store,
            force_reindex=True,
        )
    assert "Simulated disk write failure" in str(excinfo.value)

    # Restore upsert method
    temp_chroma_store.upsert_records = real_upsert

    # CRITICAL CHECK: Old collection preserved
    active_col = temp_chroma_store.client.get_collection(res_initial.collection_name)
    assert active_col.count() == 9

    # Temp collection cleaned up
    all_names = [c.name for c in temp_chroma_store.client.list_collections()]
    assert not any("_tmp_" in name for name in all_names)


# ---------------------------------------------------------------------------
# 8. Safe Force Re-indexing: Validation failure preserves old collection
# ---------------------------------------------------------------------------
def test_safe_force_reindexing_validation_failure_preserves_old_collection(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=16)
    res_initial = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=False,
    )
    col = temp_chroma_store.client.get_collection(res_initial.collection_name)
    assert col.count() == 9

    # Monkeypatch validate_collection_compatibility to simulate an HNSW space failure
    with pytest.MonkeyPatch.context() as mp:
        from disuruhsuruh_rag.vector_store import collection as col_module
        def bad_validation(*args, **kwargs):
            raise col_module.CollectionConfigurationError("Validation rejected: incompatible distance metric")

        mp.setattr(col_module, "validate_collection_compatibility", bad_validation)

        with pytest.raises(IndexingPipelineError) as excinfo:
            index_knowledge_base(
                embedding_provider=provider,
                vector_store=temp_chroma_store,
                force_reindex=True,
            )
        assert "Validation rejected: incompatible distance metric" in str(excinfo.value)

    # CRITICAL CHECK: Old collection preserved
    active_col = temp_chroma_store.client.get_collection(res_initial.collection_name)
    assert active_col.count() == 9


# ---------------------------------------------------------------------------
# 9. Preservation of unrelated collections during force re-indexing
# ---------------------------------------------------------------------------
def test_force_reindexing_preserves_unrelated_collections(temp_chroma_store: ChromaVectorStore):
    p_gemini = MockEmbeddingProvider(provider_name="gemini", model_name="gemini-embedding-001", dimensions=3072)
    p_openai = MockEmbeddingProvider(provider_name="openai", model_name="text-embedding-3-small", dimensions=1536)

    # Index both collections
    res_gemini = index_knowledge_base(embedding_provider=p_gemini, vector_store=temp_chroma_store)
    res_openai = index_knowledge_base(embedding_provider=p_openai, vector_store=temp_chroma_store)

    assert temp_chroma_store.client.get_collection(res_gemini.collection_name).count() == 9
    assert temp_chroma_store.client.get_collection(res_openai.collection_name).count() == 9

    # Force reindex gemini
    res_gemini_reindex = index_knowledge_base(
        embedding_provider=p_gemini,
        vector_store=temp_chroma_store,
        force_reindex=True,
    )

    # Gemini is fresh, OpenAI is completely untouched
    assert temp_chroma_store.client.get_collection(res_gemini_reindex.collection_name).count() == 9
    assert temp_chroma_store.client.get_collection(res_openai.collection_name).count() == 9


# ---------------------------------------------------------------------------
# 10. Different embedding configurations use different collections
# ---------------------------------------------------------------------------
def test_different_embedding_configurations_use_different_collections(temp_chroma_store: ChromaVectorStore):
    p_gemini = MockEmbeddingProvider(provider_name="gemini", model_name="gemini-embedding-001", dimensions=3072)
    p_openai = MockEmbeddingProvider(provider_name="openai", model_name="text-embedding-3-small", dimensions=1536)

    res_gemini = index_knowledge_base(embedding_provider=p_gemini, vector_store=temp_chroma_store)
    res_openai = index_knowledge_base(embedding_provider=p_openai, vector_store=temp_chroma_store)

    assert res_gemini.collection_name != res_openai.collection_name


# ---------------------------------------------------------------------------
# 11. Empty knowledge base handling
# ---------------------------------------------------------------------------
def test_empty_knowledge_base_handling(tmp_path: Path, temp_chroma_store: ChromaVectorStore):
    empty_kb_file = tmp_path / "empty_faq.json"
    empty_kb_file.write_text("[]", encoding="utf-8")

    custom_settings = Settings(knowledge_base_path=empty_kb_file)
    provider = MockEmbeddingProvider()

    with pytest.raises(IndexingPipelineError) as excinfo:
        index_knowledge_base(
            settings=custom_settings,
            embedding_provider=provider,
            vector_store=temp_chroma_store,
        )
    assert "empty" in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# 12. Invalid batch size handling
# ---------------------------------------------------------------------------
def test_invalid_batch_size_handling(temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider()
    with pytest.raises(IndexingPipelineError) as excinfo:
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=temp_chroma_store,
            batch_size=0,
        )
    assert "positive integer" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 13. KnowledgeDocument indexing support & safety checks
# ---------------------------------------------------------------------------
def _sample_knowledge_documents_payload() -> list[dict]:
    return [
        {
            "id": "KB001",
            "title": "Profil DISURUHSURUH",
            "section": "Profil dan Informasi Umum",
            "category": "umum",
            "content": "DISURUHSURUH melayani kebutuhan harian di Samarinda.",
            "keywords": ["profil", "samarinda"],
            "source": "business_kb_v1",
            "domain": "business",
            "audience": "customer",
            "status": "official",
            "version": 1,
        },
        {
            "id": "KB002",
            "title": "Tarif Antar Motor",
            "section": "Layanan Antar dan Ambil Barang",
            "category": "antar_barang",
            "content": "Tarif pengantaran dihitung berdasarkan jarak penjemputan ke tujuan.",
            "keywords": ["ongkir", "tarif motor"],
            "source": "business_kb_v1",
            "domain": "business",
            "audience": "customer",
            "status": "official",
            "version": 1,
        },
    ]


def test_index_knowledge_documents_end_to_end(tmp_path: Path, temp_chroma_store: ChromaVectorStore):
    kb_file = tmp_path / "business_kb.json"
    kb_file.write_text(json.dumps(_sample_knowledge_documents_payload()), encoding="utf-8")

    captured_texts: list[str] = []

    class CapturingMockProvider(MockEmbeddingProvider):
        def embed_documents(self, texts):
            captured_texts.extend(texts)
            return super().embed_documents(texts)

    provider = CapturingMockProvider(dimensions=32)
    result = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        kb_format="document",
        knowledge_base_path=kb_file,
    )

    assert result.success is True
    assert result.faq_entries_count is None
    assert result.documents_count == 2
    assert result.indexed_records_count == 2

    assert any("Kata kunci: profil, samarinda" in t for t in captured_texts)
    assert any("Kata kunci: ongkir, tarif motor" in t for t in captured_texts)

    col = temp_chroma_store.client.get_collection(result.collection_name)
    records = col.get(include=["documents", "metadatas"])
    assert set(records["ids"]) == {"KB001", "KB002"}
    for meta in records["metadatas"]:
        assert meta["domain"] == "business"
        assert meta["audience"] == "customer"
        assert meta["source"] == "business_kb_v1"
        assert meta["status"] == "official"
        assert meta["version"] == 1


def test_index_knowledge_documents_empty_and_invalid_format_do_not_mutate_store(tmp_path: Path):
    empty_file = tmp_path / "empty_docs.json"
    empty_file.write_text("[]", encoding="utf-8")

    mock_store = MagicMock()
    provider = MockEmbeddingProvider(dimensions=16)

    with pytest.raises(IndexingPipelineError) as exc_empty:
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="document",
            knowledge_base_path=empty_file,
        )
    assert "empty" in str(exc_empty.value).lower()
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()

    with pytest.raises(IndexingPipelineError) as exc_fmt:
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="unknown_format",  # type: ignore[arg-type]
            knowledge_base_path=empty_file,
        )
    assert "Unsupported knowledge base format" in str(exc_fmt.value)
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()


def test_index_format_mismatch_fails_before_vector_store_mutation(tmp_path: Path):
    doc_file = tmp_path / "docs.json"
    doc_file.write_text(json.dumps(_sample_knowledge_documents_payload()), encoding="utf-8")

    mock_store = MagicMock()
    provider = MockEmbeddingProvider(dimensions=16)

    # FAQ JSON selected as document format (uses default Settings faq.json)
    with pytest.raises(IndexingPipelineError):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="document",
        )
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()

    # Document JSON selected as FAQ format
    with pytest.raises(IndexingPipelineError):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="faq",
            knowledge_base_path=doc_file,
        )
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()


def test_index_explicit_path_overrides_settings_and_missing_falls_back(tmp_path: Path, temp_chroma_store: ChromaVectorStore):
    doc_file = tmp_path / "override_docs.json"
    doc_file.write_text(json.dumps(_sample_knowledge_documents_payload()), encoding="utf-8")

    custom_settings = Settings(
        _env_file=None,
        knowledge_base_format="document",
        knowledge_base_path=tmp_path / "nonexistent_settings_path.json",
    )
    provider = MockEmbeddingProvider(dimensions=16)

    # Explicit path overrides Settings path
    res = index_knowledge_base(
        settings=custom_settings,
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        knowledge_base_path=doc_file,
    )
    assert res.indexed_records_count == 2

    # Missing explicit path falls back to Settings (fails on nonexistent_settings_path.json)
    with pytest.raises(IndexingPipelineError) as excinfo:
        index_knowledge_base(
            settings=custom_settings,
            embedding_provider=provider,
            vector_store=temp_chroma_store,
        )
    assert "not found" in str(excinfo.value).lower()


def test_force_reindex_document_format_replaces_faq_collection(tmp_path: Path, temp_chroma_store: ChromaVectorStore):
    provider = MockEmbeddingProvider(dimensions=32)

    # 1. Index default FAQ dataset first
    faq_res = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=False,
    )
    assert faq_res.faq_entries_count == 9

    # 2. Force-reindex with KnowledgeDocument JSON
    doc_file = tmp_path / "business_kb.json"
    doc_file.write_text(json.dumps(_sample_knowledge_documents_payload()), encoding="utf-8")

    doc_res = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        force_reindex=True,
        kb_format="document",
        knowledge_base_path=doc_file,
    )

    assert doc_res.collection_name == faq_res.collection_name
    assert doc_res.faq_entries_count is None
    assert doc_res.documents_count == 2
    assert doc_res.indexed_records_count == 2

    col = temp_chroma_store.client.get_collection(doc_res.collection_name)
    records = col.get()
    assert set(records["ids"]) == {"KB001", "KB002"}


# ---------------------------------------------------------------------------
# 14. Multi-source KnowledgeDocument indexing & safety boundaries
# ---------------------------------------------------------------------------
def test_index_multiple_document_files_preserves_counts_and_domain_metadata(
    tmp_path: Path, temp_chroma_store: ChromaVectorStore
):
    biz_file = tmp_path / "business_kb.json"
    web_file = tmp_path / "website_kb.json"
    biz_payload = _sample_knowledge_documents_payload()
    web_payload = [
        {
            "id": "WEB-001",
            "title": "Panduan Pemesanan Website",
            "section": "Alur Pemesanan Website",
            "category": "website_order_flow",
            "content": "Pelanggan dapat memesan layanan langsung melalui browser tanpa akun.",
            "keywords": ["cara pesan", "website"],
            "source": "Website Knowledge Base v1.0",
            "domain": "website_usage",
            "audience": "customer",
            "status": "official",
            "version": 1,
        }
    ]
    biz_file.write_text(json.dumps(biz_payload), encoding="utf-8")
    web_file.write_text(json.dumps(web_payload), encoding="utf-8")

    provider = MockEmbeddingProvider(dimensions=32)
    result = index_knowledge_base(
        embedding_provider=provider,
        vector_store=temp_chroma_store,
        kb_format="document",
        knowledge_base_paths=[biz_file, web_file],
    )

    assert result.success is True
    assert result.faq_entries_count is None
    assert result.documents_count == 3
    assert result.indexed_records_count == 3

    col = temp_chroma_store.client.get_collection(result.collection_name)
    records = col.get(include=["metadatas"])
    assert set(records["ids"]) == {"KB001", "KB002", "WEB-001"}
    domains = {m["domain"] for m in records["metadatas"]}
    assert domains == {"business", "website_usage"}
    assert all(m["audience"] == "customer" for m in records["metadatas"])


def test_index_multi_source_rejects_faq_and_conflicts_before_mutation(tmp_path: Path):
    f1 = tmp_path / "a.json"
    f2 = tmp_path / "b.json"
    f1.write_text("[]", encoding="utf-8")
    f2.write_text("[]", encoding="utf-8")

    mock_store = MagicMock()
    provider = MockEmbeddingProvider(dimensions=16)

    with pytest.raises(IndexingPipelineError, match="not supported for 'faq'"):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="faq",
            knowledge_base_paths=[f1, f2],
        )
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()

    with pytest.raises(IndexingPipelineError, match="Conflicting path arguments"):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="document",
            knowledge_base_path=f1,
            knowledge_base_paths=[f1, f2],
        )
    mock_store.ensure_collection.assert_not_called()

    with pytest.raises(IndexingPipelineError, match="cannot be empty"):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="document",
            knowledge_base_paths=[],
        )
    mock_store.ensure_collection.assert_not_called()


def test_index_multi_source_failure_in_any_file_causes_zero_store_mutation(tmp_path: Path):
    valid_file = tmp_path / "valid.json"
    dup_file = tmp_path / "dup.json"
    bad_file = tmp_path / "bad.json"

    valid_file.write_text(json.dumps(_sample_knowledge_documents_payload()), encoding="utf-8")
    dup_file.write_text(json.dumps([_sample_knowledge_documents_payload()[0]]), encoding="utf-8")
    bad_file.write_text("{not valid json", encoding="utf-8")

    mock_store = MagicMock()
    provider = MockEmbeddingProvider(dimensions=16)

    # Cross-file duplicate ID
    with pytest.raises(IndexingPipelineError, match="KB001"):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="document",
            knowledge_base_paths=[valid_file, dup_file],
        )
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()

    # Malformed second file
    with pytest.raises(IndexingPipelineError):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            kb_format="document",
            knowledge_base_paths=[valid_file, bad_file],
        )
    mock_store.ensure_collection.assert_not_called()
    mock_store.prepare_rebuild_collection.assert_not_called()


def test_index_ambiguous_promotion_preserves_staging_in_pipeline(tmp_path: Path):
    """Verify pipeline does not call cleanup_collection when is_staging_safe_to_cleanup returns False."""
    doc_file = tmp_path / "docs.json"
    doc_file.write_text(json.dumps(_sample_knowledge_documents_payload()), encoding="utf-8")

    mock_store = MagicMock()
    mock_store.resolve_collection_name.return_value = "disuruhsuruh_active"
    mock_store.prepare_rebuild_collection.return_value = "staging_v_123"
    mock_store.get_collection_count.return_value = 2
    mock_store.promote_rebuild_collection.side_effect = RuntimeError("ambiguous promotion")
    mock_store.is_staging_safe_to_cleanup.return_value = False

    provider = MockEmbeddingProvider(dimensions=16)
    with pytest.raises(IndexingPipelineError, match="Safe force re-index validation/promotion failed"):
        index_knowledge_base(
            embedding_provider=provider,
            vector_store=mock_store,
            force_reindex=True,
            kb_format="document",
            knowledge_base_path=doc_file,
        )

    mock_store.is_staging_safe_to_cleanup.assert_called_once_with("staging_v_123", "disuruhsuruh_active")
    mock_store.cleanup_collection.assert_not_called()
