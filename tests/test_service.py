"""Unit tests for the shared RAG service layer initialization."""

import ast
from pathlib import Path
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
from disuruhsuruh_rag.vector_store.collection import generate_collection_name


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

    mock_col_meta = MagicMock()
    mock_col_meta.name = expected_col
    mock_col = MagicMock()
    mock_col.count.return_value = 9

    mock_store = MagicMock()
    mock_store.client.list_collections.return_value = [mock_col_meta]
    mock_store.client.get_collection.return_value = mock_col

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
    mock_store.client.get_collection.assert_called_once_with(name=expected_col)


def test_verify_knowledge_base_indexed_raises_when_missing_or_empty():
    """Verify CollectionNotIndexedError is raised when collection is absent or has 0 records."""
    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    mock_store = MagicMock()
    mock_store.client.list_collections.return_value = []

    with pytest.raises(CollectionNotIndexedError, match="belum diindeks"):
        verify_knowledge_base_indexed(mock_store, mock_emb)

    expected_col = generate_collection_name("gemini", "gemini-embedding-001", 3072)
    mock_col_meta = MagicMock()
    mock_col_meta.name = expected_col
    mock_col = MagicMock()
    mock_col.count.return_value = 0

    mock_store.client.list_collections.return_value = [mock_col_meta]
    mock_store.client.get_collection.return_value = mock_col

    with pytest.raises(CollectionNotIndexedError, match="kosong"):
        verify_knowledge_base_indexed(mock_store, mock_emb)
