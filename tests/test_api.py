"""Automated tests for Disuruhsuruh RAG FastAPI v1."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from disuruhsuruh_rag.api.main import create_app
from disuruhsuruh_rag.api.models import (
    MAX_QUERY_LENGTH,
    ChatResponse,
    ReadinessState,
    _strip_public_citations,
)
from disuruhsuruh_rag.embeddings.models import EmbeddingProviderError
from disuruhsuruh_rag.llm.exceptions import LLMAuthenticationError, LLMProviderError
from disuruhsuruh_rag.rag.exceptions import (
    RAGEmptyResponseError,
    RAGGenerationError,
    RAGInvalidQueryError,
    RAGPromptError,
    RAGRetrievalError,
    RAGUnavailableError,
)
from disuruhsuruh_rag.rag.models import RAGResponse, ResponseStatus, SourceReference
from disuruhsuruh_rag.retrieval.models import CollectionNotFoundError, RetrievalError
from disuruhsuruh_rag.service.exceptions import CollectionNotIndexedError


TEST_BEARER_TOKEN = "test-api-bearer-token-12345"


def make_rag_response(query: str = "Apa saja layanan DISURUHSURUH?") -> RAGResponse:
    """Build a complete internal RAGResponse containing sensitive/internal fields."""
    return RAGResponse(
        query=query,
        answer="Disuruhsuruh melayani Antar Barang, Titip Beli, dan Bersih-Bersih.",
        status=ResponseStatus.ANSWERED,
        sources=[
            SourceReference(
                document_id="FAQ001",
                category="layanan",
                rank=1,
                similarity=0.95,
                cosine_distance=0.05,
                metadata={"faq_id": "FAQ001", "internal_note": "secret-meta"},
            )
        ],
        retrieval_metadata={"collection_name": "disuruhsuruh_kb_gemini", "retrieved_count": 1},
        llm_provider="gemini",
        llm_model="gemini-3.8-flash",
        llm_tokens={"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
        generation_duration_seconds=0.12,
        total_duration_seconds=0.25,
    )


def make_mock_pipeline(response: RAGResponse | None = None) -> MagicMock:
    pipeline = MagicMock()
    pipeline.answer.return_value = response or make_rag_response()
    return pipeline


# ---------------------------------------------------------------------------
# 1. Health & Readiness Lifecycle
# ---------------------------------------------------------------------------
def test_health_and_ready_when_initialized(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline()

    with patch(
        "disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline",
        return_value=mock_pipeline,
    ) as mock_init:
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}
    mock_init.assert_called_once_with(check_collection=True)


def test_health_alive_and_ready_503_when_initialization_fails(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)

    with patch(
        "disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline",
        side_effect=CollectionNotIndexedError("Collection missing at C:/secret/path"),
    ):
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            ready = client.get("/ready")
            chat = client.post(
                "/chat",
                json={"query": "Apa saja layanan?"},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready"}
    assert "secret" not in ready.text
    assert chat.status_code == 503
    assert chat.json() == {"detail": "Service is not ready."}


def test_ready_returns_503_when_starting():
    app = create_app()
    app.state.readiness = ReadinessState.STARTING
    app.state.pipeline = None
    # Construct client without triggering lifespan to inspect STARTING state directly
    client = TestClient(app)
    health = client.get("/health")
    ready = client.get("/ready")

    assert health.status_code == 200
    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready"}


def test_startup_never_invokes_indexing(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline()

    with patch(
        "disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline",
        return_value=mock_pipeline,
    ) as mock_init, patch("disuruhsuruh_rag.indexing.pipeline.index_knowledge_base") as mock_index:
        app = create_app()
        with TestClient(app) as client:
            assert client.get("/ready").status_code == 200

    mock_init.assert_called_once_with(check_collection=True)
    mock_index.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Authentication
# ---------------------------------------------------------------------------
def test_chat_authentication_missing_and_invalid_token(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline()

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app) as client:
            no_auth = client.post("/chat", json={"query": "Halo?"})
            bad_scheme = client.post(
                "/chat",
                json={"query": "Halo?"},
                headers={"Authorization": f"Basic {TEST_BEARER_TOKEN}"},
            )
            wrong_token = client.post(
                "/chat",
                json={"query": "Halo?"},
                headers={"Authorization": "Bearer wrong-token"},
            )
            ok = client.post(
                "/chat",
                json={"query": "Apa saja layanan DISURUHSURUH?"},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    for resp in (no_auth, bad_scheme, wrong_token):
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"
        assert TEST_BEARER_TOKEN not in resp.text

    assert ok.status_code == 200


def test_missing_server_bearer_token_fails_closed(monkeypatch):
    monkeypatch.delenv("API_BEARER_TOKEN", raising=False)
    mock_pipeline = make_mock_pipeline()

    with patch(
        "disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline",
        return_value=mock_pipeline,
    ) as mock_init, patch("disuruhsuruh_rag.api.auth.APIAuthSettings") as mock_auth_cls:
        mock_auth_cls.return_value = SimpleNamespace(api_bearer_token=None)
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            ready = client.get("/ready")
            chat = client.post(
                "/chat",
                json={"query": "Halo?"},
                headers={"Authorization": "Bearer any-token"},
            )

    assert health.status_code == 200
    assert ready.status_code == 503
    assert chat.status_code == 401
    mock_init.assert_not_called()


def test_whitespace_only_server_bearer_token_fails_closed(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", "   ")
    mock_pipeline = make_mock_pipeline()

    with patch(
        "disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline",
        return_value=mock_pipeline,
    ) as mock_init:
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            ready = client.get("/ready")
            chat_with_spaces = client.post(
                "/chat",
                json={"query": "Halo?"},
                headers={"Authorization": "Bearer    "},
            )
            chat_with_token = client.post(
                "/chat",
                json={"query": "Halo?"},
                headers={"Authorization": "Bearer any-token"},
            )

    assert health.status_code == 200
    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready"}
    assert chat_with_spaces.status_code == 401
    assert chat_with_token.status_code == 401
    assert chat_with_token.headers.get("www-authenticate") == "Bearer"
    mock_init.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Request Validation & Public Response Filtering
# ---------------------------------------------------------------------------
def test_chat_response_filters_internal_fields_and_metadata(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline(make_rag_response(query="Apa saja layanan DISURUHSURUH?"))

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/chat",
                json={"query": "  Apa saja layanan DISURUHSURUH?  "},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {"query", "answer", "status", "sources"}
    assert data["query"] == "Apa saja layanan DISURUHSURUH?"
    assert data["status"] == "answered"
    assert len(data["sources"]) == 1
    assert set(data["sources"][0].keys()) == {"category", "rank", "similarity"}
    assert data["sources"][0] == {"category": "layanan", "rank": 1, "similarity": 0.95}
    for forbidden in (
        "document_id",
        "FAQ001",
        "secret-meta",
        "retrieval_metadata",
        "llm_provider",
        "llm_model",
        "llm_tokens",
        "cosine_distance",
        "generation_duration_seconds",
        "total_duration_seconds",
    ):
        assert forbidden not in resp.text
    mock_pipeline.answer.assert_called_once_with(query="Apa saja layanan DISURUHSURUH?")


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   \t\n  "},
        {"query": "a" * (MAX_QUERY_LENGTH + 1)},
        {"query": 12345},
        {"query": "Halo?", "model": "gpt-4o"},
        {},
    ],
)
def test_chat_invalid_requests_return_422_without_echoing_input(monkeypatch, payload):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline()

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/chat",
                json=payload,
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert resp.status_code == 422
    assert resp.json() == {"detail": "Invalid request payload."}
    mock_pipeline.answer.assert_not_called()


def test_chat_accepts_exactly_1000_chars_after_trimming(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    exact_query = "a" * MAX_QUERY_LENGTH
    mock_pipeline = make_mock_pipeline(make_rag_response(query=exact_query))

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/chat",
                json={"query": f"  {exact_query}  "},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert resp.status_code == 200
    mock_pipeline.answer.assert_called_once_with(query=exact_query)


def test_chat_rejects_1001_chars_with_surrounding_whitespace_without_echoing(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline()
    marker = "UNIQUE_QUERY_MARKER_"
    oversized_query = f"  {marker}{'a' * (MAX_QUERY_LENGTH + 1 - len(marker))}  "

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/chat",
                json={"query": oversized_query},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert resp.status_code == 422
    assert resp.json() == {"detail": "Invalid request payload."}
    assert marker not in resp.text
    mock_pipeline.answer.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Sanitized Error Mapping
# ---------------------------------------------------------------------------
def _make_embedding_retrieval_error() -> RAGRetrievalError:
    emb_err = EmbeddingProviderError("Gemini API key AIzaSecret1234567890 failed")
    ret_err = RetrievalError(f"Embedding generation failed for query: {emb_err}")
    ret_err.__cause__ = emb_err
    return RAGRetrievalError(f"Retrieval operation failed: {ret_err}", original_error=ret_err)


def _make_internal_retrieval_error() -> RAGRetrievalError:
    col_err = CollectionNotFoundError("Collection 'disuruhsuruh_kb' missing at C:/internal/db")
    return RAGRetrievalError(f"Retrieval operation failed: {col_err}", original_error=col_err)


@pytest.mark.parametrize(
    ("raised_exc", "expected_status"),
    [
        (RAGInvalidQueryError("empty query"), 422),
        (RAGUnavailableError("Gemini 503 overload"), 502),
        (RAGEmptyResponseError("empty LLM text"), 502),
        (
            RAGGenerationError(
                "LLM auth failed with key AIzaSecret1234567890",
                original_error=LLMAuthenticationError("401 from Gemini"),
            ),
            502,
        ),
        (
            RAGGenerationError(
                "LLM provider failed",
                original_error=LLMProviderError("500 upstream"),
            ),
            502,
        ),
        (
            RAGGenerationError(
                "Unexpected bug in Python code",
                original_error=RuntimeError("internal bug"),
            ),
            500,
        ),
        (_make_embedding_retrieval_error(), 502),
        (_make_internal_retrieval_error(), 500),
        (RAGPromptError("template failure"), 500),
        (RuntimeError("raw secret path C:/Users/secret"), 500),
    ],
)
def test_chat_error_mapping_and_sanitization(monkeypatch, raised_exc, expected_status):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    mock_pipeline = make_mock_pipeline()
    mock_pipeline.answer.side_effect = raised_exc

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/chat",
                json={"query": "Apa saja layanan?"},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert resp.status_code == expected_status
    body = resp.json()
    assert set(body.keys()) == {"detail"}
    for leaked in ("AIza", "Gemini", "C:/", "internal bug", "template failure", "overload", "disuruhsuruh_kb"):
        assert leaked not in body["detail"]


# ---------------------------------------------------------------------------
# 5. API Logging Configuration
# ---------------------------------------------------------------------------
def test_configure_api_logging_respects_env_and_avoids_duplicate_handlers(monkeypatch):
    import io
    import logging
    from disuruhsuruh_rag.api.lifespan import configure_api_logging

    pkg_logger = logging.getLogger("disuruhsuruh_rag")
    root_logger = logging.getLogger()
    original_level = pkg_logger.level
    original_handlers = list(pkg_logger.handlers)
    original_propagate = pkg_logger.propagate
    saved_root_handlers = list(root_logger.handlers)

    try:
        pkg_logger.handlers.clear()
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")

        level1 = configure_api_logging()
        assert level1 == logging.DEBUG
        assert pkg_logger.level == logging.DEBUG

        # Invalid level falls back safely to INFO
        monkeypatch.setenv("LOG_LEVEL", "NOT_A_LEVEL")
        level2 = configure_api_logging()
        assert level2 == logging.INFO
        assert pkg_logger.level == logging.INFO

        # Case 1: Root has an existing handler -> propagate=True even if previously False
        root_stream = io.StringIO()
        root_handler = logging.StreamHandler(root_stream)
        root_logger.handlers[:] = [root_handler]
        pkg_logger.handlers.clear()
        pkg_logger.propagate = False

        configure_api_logging("INFO")
        assert pkg_logger.propagate is True
        assert len(pkg_logger.handlers) == 0
        logging.getLogger("disuruhsuruh_rag.api.test").info("root-captured-msg")
        assert "root-captured-msg" in root_stream.getvalue()

        # Case 2: Standalone mode without root handlers -> attaches 1 StreamHandler, propagate=False
        root_logger.handlers.clear()
        pkg_logger.handlers.clear()
        standalone_stream = io.StringIO()
        with patch("disuruhsuruh_rag.api.lifespan.logging.StreamHandler", return_value=logging.StreamHandler(standalone_stream)):
            configure_api_logging("WARNING")
            configure_api_logging("WARNING")

        assert len(pkg_logger.handlers) == 1
        assert pkg_logger.propagate is False
        logging.getLogger("disuruhsuruh_rag.api.test").warning("standalone-msg")
        assert "standalone-msg" in standalone_stream.getvalue()

        # Case 3: Existing handler on pkg_logger is preserved without duplication
        custom_handler = logging.NullHandler()
        pkg_logger.handlers[:] = [custom_handler]
        configure_api_logging("INFO")
        assert pkg_logger.handlers == [custom_handler]
    finally:
        root_logger.handlers[:] = saved_root_handlers
        pkg_logger.handlers[:] = original_handlers
        pkg_logger.setLevel(original_level)
        pkg_logger.propagate = original_propagate


def test_api_logging_captured_by_pytest_caplog(caplog, monkeypatch):
    import logging
    from disuruhsuruh_rag.api.lifespan import configure_api_logging

    pkg_logger = logging.getLogger("disuruhsuruh_rag")
    original_level = pkg_logger.level
    original_handlers = list(pkg_logger.handlers)
    original_propagate = pkg_logger.propagate

    try:
        pkg_logger.handlers.clear()
        pkg_logger.propagate = False
        monkeypatch.setenv("LOG_LEVEL", "INFO")

        configure_api_logging()
        with caplog.at_level(logging.INFO, logger="disuruhsuruh_rag"):
            logging.getLogger("disuruhsuruh_rag.api.lifespan").info("caplog-visible-msg")

        assert "caplog-visible-msg" in caplog.text
    finally:
        pkg_logger.handlers[:] = original_handlers
        pkg_logger.setLevel(original_level)
        pkg_logger.propagate = original_propagate


# ---------------------------------------------------------------------------
# 6. Public Citation Sanitization
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw_text", "expected_text"),
    [
        (
            "Tarif antar motor 5 km adalah Rp19.000 [BIZ-007].",
            "Tarif antar motor 5 km adalah Rp19.000.",
        ),
        (
            "Ikuti panduan pemesanan pada website [WEB-003].",
            "Ikuti panduan pemesanan pada website.",
        ),
        (
            "Tarif Light Cleaning Rp60.000 per jam [ BIZ-009 ].",
            "Tarif Light Cleaning Rp60.000 per jam.",
        ),
        (
            "Estimasi website dihitung otomatis【WEB-009】.",
            "Estimasi website dihitung otomatis.",
        ),
        (
            "Jam kerja 08.00–22.00 WITA [FAQ001], pelacakan /track [FAQWEB-010], pembatalan [FAQ BIZ-013].",
            "Jam kerja 08.00–22.00 WITA, pelacakan /track, pembatalan.",
        ),
        (
            "Layanan utama ([WEB-001]) meliputi Titip Beli (lihat [BIZ-004]) dan Cleaning (Referensi: [BIZ-009]).",
            "Layanan utama meliputi Titip Beli dan Cleaning.",
        ),
        (
            "Biaya terpisah\u202f[BIZ-004][BIZ-005], dan dapat berubah (lihat [WEB-001] dan [BIZ-001]).",
            "Biaya terpisah, dan dapat berubah.",
        ),
    ],
)
def test_strip_public_citations_variants(raw_text, expected_text):
    assert _strip_public_citations(raw_text) == expected_text


def test_strip_public_citations_preserves_markdown_links_and_non_citation_text():
    raw_answer = (
        "Berikut alur pemesanan **Antar Barang** ([WEB-004]):\n\n"
        "1. Buka [formulir pemesanan](/order) (tanpa akun [1]).\n"
        "2. Pilih kendaraan:\n"
        "   - **Motor**: Standar atau Berat [BIZ-002]\n"
        "   - **Mobil Pickup**: (minimum 2 jam bila butuh helper) 【BIZ-007】\n\n"
        "[Catatan] Harga acuan [lihat panduan](https://example.com) dapat berubah."
    )
    expected_answer = (
        "Berikut alur pemesanan **Antar Barang**:\n\n"
        "1. Buka [formulir pemesanan](/order) (tanpa akun [1]).\n"
        "2. Pilih kendaraan:\n"
        "   - **Motor**: Standar atau Berat\n"
        "   - **Mobil Pickup**: (minimum 2 jam bila butuh helper)\n\n"
        "[Catatan] Harga acuan [lihat panduan](https://example.com) dapat berubah."
    )

    assert _strip_public_citations(raw_answer) == expected_answer


def test_chat_response_strips_citations_without_mutating_rag_response_or_sources(monkeypatch):
    monkeypatch.setenv("API_BEARER_TOKEN", TEST_BEARER_TOKEN)
    raw_rag = make_rag_response(query="Bagaimana ketentuan layanan?")
    original_raw_answer = (
        "Tarif dasar Rp19.000 [BIZ-003], langkah website ([WEB-003]), "
        "pembatalan [FAQ BIZ-013], dan estimasi【WEB-009】."
    )
    raw_rag.answer = original_raw_answer
    mock_pipeline = make_mock_pipeline(raw_rag)

    projected = ChatResponse.from_rag_response(raw_rag)
    assert raw_rag.answer == original_raw_answer
    assert raw_rag.sources[0].document_id == "FAQ001"
    assert projected.answer == "Tarif dasar Rp19.000, langkah website, pembatalan, dan estimasi."
    assert len(projected.sources) == 1
    assert projected.sources[0].model_dump() == {"category": "layanan", "rank": 1, "similarity": 0.95}

    with patch("disuruhsuruh_rag.api.lifespan.initialize_rag_pipeline", return_value=mock_pipeline):
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/chat",
                json={"query": "Bagaimana ketentuan layanan?"},
                headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "Tarif dasar Rp19.000, langkah website, pembatalan, dan estimasi."
    assert data["sources"] == [{"category": "layanan", "rank": 1, "similarity": 0.95}]
    for marker in ("BIZ-003", "WEB-003", "FAQ BIZ-013", "WEB-009", "FAQ001"):
        assert marker not in resp.text
