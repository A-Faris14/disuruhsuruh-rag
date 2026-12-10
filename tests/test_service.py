"""Unit tests for the shared RAG service layer initialization."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest

from disuruhsuruh_rag.cli import exceptions as cli_exceptions
from disuruhsuruh_rag.cli import initialization as cli_initialization
from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.rag.pipeline import RAGPipeline
from disuruhsuruh_rag.service import (
    CollectionNotIndexedError,
    initialize_rag_pipeline,
    verify_knowledge_base_indexed,
)
from disuruhsuruh_rag.vector_store import (
    CollectionConfigurationError,
    QdrantVectorStore,
    VectorDimensionMismatchError,
    generate_collection_name,
)


def test_service_layer_has_no_cli_imports():
    """Verify the shared service package does not import from disuruhsuruh_rag.cli."""
    service_dir = Path(__file__).resolve().parents[1] / "src" / "disuruhsuruh_rag" / "service"
    for py_file in service_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "disuruhsuruh_rag.cli" not in alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "disuruhsuruh_rag.cli" not in node.module


def test_cli_compatibility_wrappers_delegate_to_service():
    """Verify CLI initialization and exception modules delegate to the shared service layer."""
    assert cli_initialization.initialize_rag_pipeline is initialize_rag_pipeline
    assert cli_initialization.verify_knowledge_base_indexed is verify_knowledge_base_indexed
    assert cli_exceptions.CollectionNotIndexedError is CollectionNotIndexedError


def test_initialize_rag_pipeline_with_injected_dependencies():
    """Verify initialize_rag_pipeline wires injected components into a RAGPipeline."""
    mock_settings = Settings(_env_file=None)
    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    mock_store = MagicMock()
    mock_llm = MagicMock()

    pipeline = initialize_rag_pipeline(
        settings=mock_settings,
        embedding_provider=mock_emb,
        vector_store=mock_store,
        llm_provider=mock_llm,
        check_collection=False,
    )

    assert isinstance(pipeline, RAGPipeline)
    assert pipeline.settings is mock_settings
    assert pipeline.retrieval_engine.provider is mock_emb
    assert pipeline.retrieval_engine.vector_store is mock_store
    assert pipeline.llm_provider is mock_llm


def test_initialize_rag_pipeline_preflight_check_and_no_auto_index():
    """Verify preflight check runs when check_collection=True without calling index_knowledge_base."""
    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    expected_col = generate_collection_name(
        provider_name=mock_emb.provider_name,
        model_name=mock_emb.model_name,
        dimensions=mock_emb.dimensions,
    )

    mock_store = MagicMock()
    mock_store.resolve_collection_name.return_value = expected_col
    mock_store.collection_exists.return_value = True
    mock_store.get_collection_count.return_value = 9

    with patch("disuruhsuruh_rag.indexing.pipeline.index_knowledge_base") as mock_index:
        pipeline = initialize_rag_pipeline(
            settings=Settings(_env_file=None),
            embedding_provider=mock_emb,
            vector_store=mock_store,
            llm_provider=MagicMock(),
            check_collection=True,
        )

    assert isinstance(pipeline, RAGPipeline)
    mock_index.assert_not_called()
    mock_store.resolve_collection_name.assert_called_once_with(mock_emb)
    mock_store.collection_exists.assert_called_once_with(expected_col)
    mock_store.validate_collection.assert_called_once_with(
        collection_name=expected_col,
        embedding_provider=mock_emb,
    )
    mock_store.get_collection_count.assert_called_once_with(expected_col)


def test_verify_knowledge_base_indexed_raises_when_missing_or_empty():
    """Verify CollectionNotIndexedError is raised when collection is absent or has 0 records."""
    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    mock_store = MagicMock()
    mock_store.resolve_collection_name.return_value = "disuruhsuruh_active"
    mock_store.collection_exists.return_value = False

    with pytest.raises(CollectionNotIndexedError, match="belum diindeks"):
        verify_knowledge_base_indexed(mock_store, mock_emb)

    mock_store.collection_exists.return_value = True
    mock_store.get_collection_count.return_value = 0

    with pytest.raises(CollectionNotIndexedError, match="kosong"):
        verify_knowledge_base_indexed(mock_store, mock_emb)


def test_verify_knowledge_base_indexed_qdrant_alias_read_only_validation():
    """Verify Qdrant runtime verification checks alias -> physical -> vector config -> count > 0."""
    mock_client = MagicMock()
    store = QdrantVectorStore(collection_alias="disuruhsuruh_active", client=mock_client)
    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    physical = "disuruhsuruh_gemini_gemini_embedding_001_3072_8ecbff6b_v_abc123"
    mock_client.get_aliases.return_value = SimpleNamespace(
        aliases=[SimpleNamespace(alias_name="disuruhsuruh_active", collection_name=physical)]
    )
    mock_client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=physical)]
    )
    mock_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3072, distance="Cosine"))),
        points_count=29,
    )
    mock_client.count.return_value = SimpleNamespace(count=29)

    resolved = verify_knowledge_base_indexed(store, mock_emb)
    assert resolved == "disuruhsuruh_active"
    mock_client.create_collection.assert_not_called()
    mock_client.update_collection_aliases.assert_not_called()
    mock_client.upsert.assert_not_called()

    # Missing alias
    mock_client.get_aliases.return_value = SimpleNamespace(aliases=[])
    with pytest.raises(CollectionNotIndexedError):
        verify_knowledge_base_indexed(store, mock_emb)

    # Dangling alias (points to missing physical collection)
    mock_client.get_aliases.return_value = SimpleNamespace(
        aliases=[SimpleNamespace(alias_name="disuruhsuruh_active", collection_name=physical)]
    )
    mock_client.get_collections.return_value = SimpleNamespace(collections=[])
    with pytest.raises(CollectionNotIndexedError):
        verify_knowledge_base_indexed(store, mock_emb)

    # Invalid dimension
    mock_client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=physical)]
    )
    mock_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=1536, distance="Cosine"))),
        points_count=29,
    )
    with pytest.raises(VectorDimensionMismatchError):
        verify_knowledge_base_indexed(store, mock_emb)

    # Invalid distance metric
    mock_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3072, distance="Euclid"))),
        points_count=29,
    )
    with pytest.raises(CollectionConfigurationError):
        verify_knowledge_base_indexed(store, mock_emb)

    # Empty collection
    mock_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3072, distance="Cosine"))),
        points_count=0,
    )
    mock_client.count.return_value = SimpleNamespace(count=0)
    with pytest.raises(CollectionNotIndexedError, match="kosong"):
        verify_knowledge_base_indexed(store, mock_emb)
