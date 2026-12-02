"""Comprehensive tests for the embedding subsystem."""

import os
from unittest.mock import MagicMock, patch
import pytest

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.embeddings.models import (
    BaseEmbeddingProvider,
    EmbeddingConfigurationError,
    EmbeddingValidationError,
    EmbeddingProviderError,
)
from disuruhsuruh_rag.embeddings.base import AbstractEmbeddingProvider
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider
from disuruhsuruh_rag.embeddings.providers.gemini import GeminiEmbeddingProvider
from disuruhsuruh_rag.embeddings.providers.openai import OpenAIEmbeddingProvider
from disuruhsuruh_rag.embeddings.providers.bge_m3 import BGEM3EmbeddingProvider


# ---------------------------------------------------------------------------
# 1. Common embedding interface verification
# ---------------------------------------------------------------------------
def test_providers_implement_protocol():
    """Verify that all three providers inherit from AbstractEmbeddingProvider and satisfy interface."""
    assert issubclass(GeminiEmbeddingProvider, AbstractEmbeddingProvider)
    assert issubclass(OpenAIEmbeddingProvider, AbstractEmbeddingProvider)
    assert issubclass(BGEM3EmbeddingProvider, AbstractEmbeddingProvider)

    # Instantiate or inspect methods
    for cls in (GeminiEmbeddingProvider, OpenAIEmbeddingProvider, BGEM3EmbeddingProvider):
        assert hasattr(cls, "embed_documents")
        assert hasattr(cls, "embed_query")
        assert hasattr(cls, "get_info")
        assert hasattr(cls, "provider_name")
        assert hasattr(cls, "model_name")
        assert hasattr(cls, "dimensions")


# ---------------------------------------------------------------------------
# 2. Gemini provider initialization
# ---------------------------------------------------------------------------
def test_gemini_provider_init_success():
    with patch("google.genai.Client") as mock_client:
        provider = GeminiEmbeddingProvider(
            api_key="mock-gemini-key",
            model_name="gemini-embedding-001",
            dimensions=3072,
        )
        assert provider.provider_name == "gemini"
        assert provider.model_name == "gemini-embedding-001"
        assert provider.dimensions == 3072
        info = provider.get_info()
        assert info.provider_name == "gemini"
        assert info.dimensions == 3072


# ---------------------------------------------------------------------------
# 3. OpenAI provider initialization
# ---------------------------------------------------------------------------
def test_openai_provider_init_success():
    with patch("openai.OpenAI") as mock_client:
        provider = OpenAIEmbeddingProvider(
            api_key="mock-openai-key",
            model_name="text-embedding-3-small",
            dimensions=1536,
        )
        assert provider.provider_name == "openai"
        assert provider.model_name == "text-embedding-3-small"
        assert provider.dimensions == 1536
        info = provider.get_info()
        assert info.provider_name == "openai"
        assert info.dimensions == 1536


# ---------------------------------------------------------------------------
# 4. BGE-M3 lazy initialization
# ---------------------------------------------------------------------------
def test_bge_m3_lazy_initialization():
    provider = BGEM3EmbeddingProvider(
        model_name="BAAI/bge-m3",
        dimensions=1024,
        device="cpu",
    )
    assert provider.provider_name == "bge_m3"
    assert provider.model_name == "BAAI/bge-m3"
    assert provider.dimensions == 1024
    # The actual heavy model must NOT be loaded yet
    assert provider._model is None


# ---------------------------------------------------------------------------
# 5. Factory selection for all three providers
# ---------------------------------------------------------------------------
def test_factory_creates_gemini():
    settings = Settings(
        embedding_provider="gemini",
        gemini_api_key="mock-key",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimensions=3072,
    )
    with patch("google.genai.Client"):
        provider = create_embedding_provider(settings)
        assert isinstance(provider, GeminiEmbeddingProvider)
        assert provider.dimensions == 3072


def test_factory_creates_openai():
    settings = Settings(
        embedding_provider="openai",
        openai_api_key="mock-key",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_dimensions=1536,
    )
    with patch("openai.OpenAI"):
        provider = create_embedding_provider(settings)
        assert isinstance(provider, OpenAIEmbeddingProvider)
        assert provider.dimensions == 1536


def test_factory_creates_bge_m3():
    settings = Settings(
        embedding_provider="bge_m3",
        bge_m3_model="BAAI/bge-m3",
        bge_m3_dimensions=1024,
    )
    provider = create_embedding_provider(settings)
    assert isinstance(provider, BGEM3EmbeddingProvider)
    assert provider.dimensions == 1024
    assert provider._model is None


# ---------------------------------------------------------------------------
# 6. Unsupported provider handling
# ---------------------------------------------------------------------------
def test_factory_unsupported_provider():
    settings = Settings(embedding_provider="gemini", gemini_api_key="key")
    settings.embedding_provider = "unsupported_provider"  # type: ignore
    with pytest.raises(EmbeddingConfigurationError) as excinfo:
        create_embedding_provider(settings)
    assert "Unsupported embedding provider" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 7. Missing API key handling
# ---------------------------------------------------------------------------
def test_gemini_missing_api_key():
    with pytest.raises(EmbeddingConfigurationError) as excinfo:
        GeminiEmbeddingProvider(api_key=None)
    assert "Gemini API key is missing" in str(excinfo.value)


def test_openai_missing_api_key():
    with pytest.raises(EmbeddingConfigurationError) as excinfo:
        OpenAIEmbeddingProvider(api_key="")
    assert "OpenAI API key is missing" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 8. Document embedding output structure & mocks
# ---------------------------------------------------------------------------
def test_gemini_embed_documents_output_structure():
    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = mock_client_cls.return_value

        mock_emb1 = MagicMock()
        mock_emb1.values = [0.1] * 3072
        mock_emb2 = MagicMock()
        mock_emb2.values = [0.2] * 3072

        mock_resp = MagicMock()
        mock_resp.embeddings = [mock_emb1, mock_emb2]
        mock_instance.models.embed_content.return_value = mock_resp

        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        docs = ["Doc 1", "Doc 2"]
        vectors = provider.embed_documents(docs)

        assert len(vectors) == 2
        assert len(vectors[0]) == 3072
        assert len(vectors[1]) == 3072
        assert vectors[0][0] == pytest.approx(0.1)
        assert vectors[1][0] == pytest.approx(0.2)


def test_openai_embed_documents_output_structure():
    with patch("openai.OpenAI") as mock_client_cls:
        mock_instance = mock_client_cls.return_value

        mock_item1 = MagicMock()
        mock_item1.index = 0
        mock_item1.embedding = [0.05] * 1536

        mock_item2 = MagicMock()
        mock_item2.index = 1
        mock_item2.embedding = [0.09] * 1536

        mock_resp = MagicMock()
        mock_resp.data = [mock_item1, mock_item2]
        mock_instance.embeddings.create.return_value = mock_resp

        provider = OpenAIEmbeddingProvider(api_key="key", dimensions=1536)
        docs = ["Doc 1", "Doc 2"]
        vectors = provider.embed_documents(docs)

        assert len(vectors) == 2
        assert len(vectors[0]) == 1536
        assert len(vectors[1]) == 1536


# ---------------------------------------------------------------------------
# 9. Query embedding output structure
# ---------------------------------------------------------------------------
def test_gemini_embed_query_structure():
    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = mock_client_cls.return_value

        mock_emb = MagicMock()
        mock_emb.values = [0.5] * 3072
        mock_resp = MagicMock()
        mock_resp.embeddings = [mock_emb]
        mock_instance.models.embed_content.return_value = mock_resp

        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        vector = provider.embed_query("Apa itu Disuruhsuruh?")
        assert isinstance(vector, list)
        assert len(vector) == 3072
        assert vector[0] == pytest.approx(0.5)


def test_openai_embed_query_structure():
    with patch("openai.OpenAI") as mock_client_cls:
        mock_instance = mock_client_cls.return_value

        mock_item = MagicMock()
        mock_item.embedding = [0.7] * 1536
        mock_resp = MagicMock()
        mock_resp.data = [mock_item]
        mock_instance.embeddings.create.return_value = mock_resp

        provider = OpenAIEmbeddingProvider(api_key="key", dimensions=1536)
        vector = provider.embed_query("Query?")
        assert len(vector) == 1536
        assert vector[0] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# 10. Batch ordering preservation
# ---------------------------------------------------------------------------
def test_openai_batch_ordering_preserved_even_if_api_returns_unordered():
    with patch("openai.OpenAI") as mock_client_cls:
        mock_instance = mock_client_cls.return_value

        item_second = MagicMock(index=1, embedding=[2.0] * 1536)
        item_first = MagicMock(index=0, embedding=[1.0] * 1536)

        mock_resp = MagicMock(data=[item_second, item_first])
        mock_instance.embeddings.create.return_value = mock_resp

        provider = OpenAIEmbeddingProvider(api_key="key", dimensions=1536)
        vectors = provider.embed_documents(["First", "Second"])

        assert vectors[0][0] == pytest.approx(1.0)
        assert vectors[1][0] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 11. One input text produces one vector
# ---------------------------------------------------------------------------
def test_one_text_produces_one_vector():
    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = mock_client_cls.return_value
        mock_instance.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.1] * 3072)]
        )

        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        vectors = provider.embed_documents(["Single Doc"])
        assert len(vectors) == 1
        assert len(vectors[0]) == 3072


# ---------------------------------------------------------------------------
# 12. Embedding dimension validation
# ---------------------------------------------------------------------------
def test_embedding_dimension_mismatch_raises_error():
    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = mock_client_cls.return_value
        # Provider configured for 3072, but mock returns 768
        mock_instance.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=[0.1] * 768)]
        )

        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        with pytest.raises(EmbeddingValidationError) as excinfo:
            provider.embed_documents(["Test"])
        assert "dimension mismatch" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 13. Invalid vector value validation (NaN / Inf)
# ---------------------------------------------------------------------------
def test_invalid_vector_values_nan_inf_rejected():
    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = mock_client_cls.return_value
        bad_vector = [0.1] * 3071 + [float("nan")]
        mock_instance.models.embed_content.return_value = MagicMock(
            embeddings=[MagicMock(values=bad_vector)]
        )

        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        with pytest.raises(EmbeddingValidationError) as excinfo:
            provider.embed_documents(["Test"])
        assert "non-finite value" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 14. Empty input handling
# ---------------------------------------------------------------------------
def test_empty_document_list_rejected():
    with patch("google.genai.Client"):
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        with pytest.raises(EmbeddingValidationError) as excinfo:
            provider.embed_documents([])
        assert "cannot be empty" in str(excinfo.value)


def test_empty_string_in_documents_rejected():
    with patch("google.genai.Client"):
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        with pytest.raises(EmbeddingValidationError) as excinfo:
            provider.embed_documents(["Valid text", "   "])
        assert "cannot be empty" in str(excinfo.value)


def test_empty_query_string_rejected():
    with patch("google.genai.Client"):
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        with pytest.raises(EmbeddingValidationError) as excinfo:
            provider.embed_query("   ")
        assert "cannot be empty" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 15. Provider error handling & BGE-M3 mock
# ---------------------------------------------------------------------------
def test_gemini_api_call_exception_wrapped():
    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = mock_client_cls.return_value
        mock_instance.models.embed_content.side_effect = RuntimeError("Network timeout")

        provider = GeminiEmbeddingProvider(api_key="key", dimensions=3072)
        with pytest.raises(EmbeddingProviderError) as excinfo:
            provider.embed_documents(["Test"])
        assert "Network timeout" in str(excinfo.value)


def test_bge_m3_mock_inference():
    provider = BGEM3EmbeddingProvider(dimensions=1024)

    mock_sentence_transformer = MagicMock()
    # Mock returning raw lists of floats
    mock_sentence_transformer.encode.return_value = [
        [0.01] * 1024,
        [0.02] * 1024,
    ]

    with patch.object(provider, "_ensure_model_loaded", return_value=mock_sentence_transformer):
        docs = ["Teks 1", "Teks 2"]
        vectors = provider.embed_documents(docs)
        assert len(vectors) == 2
        assert len(vectors[0]) == 1024
        assert vectors[0][0] == pytest.approx(0.01)


def test_bge_m3_missing_dependencies_raises_configuration_error():
    provider = BGEM3EmbeddingProvider()
    with patch.dict("sys.modules", {"sentence_transformers": None}):
        with pytest.raises(EmbeddingConfigurationError) as excinfo:
            provider.embed_documents(["Teks"])
        assert "Optional local embedding dependencies are not installed" in str(excinfo.value)


def test_bge_m3_concurrent_lazy_initialization_loads_once():
    """Verify simultaneous _ensure_model_loaded calls instantiate SentenceTransformer only once."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import types

    provider = BGEM3EmbeddingProvider()
    created_instances = []
    start_barrier = threading.Barrier(6)

    def fake_sentence_transformer(model_name: str, device: str):
        time.sleep(0.05)
        instance = MagicMock()
        created_instances.append(instance)
        return instance

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = fake_sentence_transformer

    def worker():
        start_barrier.wait()
        return provider._ensure_model_loaded()

    with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: worker(), range(6)))

    assert len(created_instances) == 1
    assert all(res is created_instances[0] for res in results)


def test_bge_m3_failed_model_initialization_releases_lock_and_allows_retry():
    """Verify failed _ensure_model_loaded leaves _model=None, releases lock, and allows retry."""
    import types

    provider = BGEM3EmbeddingProvider()
    mock_model = MagicMock()
    calls = {"count": 0}

    def flaky_sentence_transformer(model_name: str, device: str):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated load failure")
        return mock_model

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = flaky_sentence_transformer

    with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
        with pytest.raises(EmbeddingProviderError, match="Failed to load local BGE-M3 model"):
            provider._ensure_model_loaded()

        assert provider._model is None
        assert not provider._model_lock.locked()

        loaded = provider._ensure_model_loaded()
        assert loaded is mock_model
        assert provider._model is mock_model
        assert calls["count"] == 2


# ---------------------------------------------------------------------------
# Optional Manual Live Integration Tests (Skipped by default in pytest)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.getenv("RUN_LIVE_EMBEDDING_TESTS"),
    reason="Live embedding tests require RUN_LIVE_EMBEDDING_TESTS=1 and valid credentials",
)
def test_live_gemini_embedding():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        pytest.skip("GEMINI_API_KEY not set")
    provider = GeminiEmbeddingProvider(api_key=key, dimensions=3072)
    vec = provider.embed_query("Apa itu Disuruhsuruh?")
    assert len(vec) == 3072
    assert all(isinstance(x, float) for x in vec)
