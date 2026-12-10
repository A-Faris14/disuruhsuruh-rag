"""Automated tests for the Disuruhsuruh RAG Command Line Interface (CLI)."""

from io import StringIO
from unittest.mock import MagicMock, patch
import pytest

from disuruhsuruh_rag.cli.app import CLIApp
from disuruhsuruh_rag.cli.exceptions import CollectionNotIndexedError
from disuruhsuruh_rag.cli.formatter import (
    format_answer,
    format_error,
    format_goodbye,
    format_sources,
    format_welcome_banner,
)
from disuruhsuruh_rag.cli.initialization import (
    initialize_rag_pipeline,
    verify_knowledge_base_indexed,
)
from disuruhsuruh_rag.cli.main import main
from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.indexing.models import IndexingResult
from disuruhsuruh_rag.rag.exceptions import (
    RAGGenerationError,
    RAGInvalidQueryError,
    RAGRetrievalError,
    RAGUnavailableError,
)
from disuruhsuruh_rag.rag.models import (
    RAGResponse,
    ResponseStatus,
    SourceReference,
)
from disuruhsuruh_rag.rag.pipeline import RAGPipeline


# ---------------------------------------------------------------------------
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------
def make_mock_rag_response(
    answer: str = "Disuruhsuruh melayani Antar Barang dan Titip Beli [FAQ001].",
    sources=None,
) -> RAGResponse:
    """Create a structured RAGResponse for testing."""
    if sources is None:
        sources = [
            SourceReference(
                document_id="FAQ001",
                category="layanan",
                rank=1,
                similarity=0.91,
                cosine_distance=0.09,
            )
        ]
    return RAGResponse(
        query="Layanan apa saja?",
        answer=answer,
        status=ResponseStatus.ANSWERED,
        sources=sources,
        llm_provider="mock_llm",
        llm_model="mock-model",
        generation_duration_seconds=0.1,
        total_duration_seconds=0.2,
    )


def make_mock_pipeline(mock_response=None):
    """Create a mock RAGPipeline."""
    pipeline = MagicMock(spec=RAGPipeline)
    pipeline.llm_provider.provider_name = "gemini"
    pipeline.llm_provider.model_name = "gemini-3.8-flash"
    if mock_response is None:
        mock_response = make_mock_rag_response()
    pipeline.answer.return_value = mock_response
    return pipeline


# ---------------------------------------------------------------------------
# 1. Output Formatter Tests
# ---------------------------------------------------------------------------
def test_welcome_banner_formatting():
    """Verify welcome banner contains Indonesian title and commands."""
    banner = format_welcome_banner(show_sources=False, provider_name="gemini", model_name="gemini-3.8-flash")
    assert "Disuruhsuruh RAG Chatbot" in banner
    assert "/exit" in banner
    assert "/quit" in banner
    assert "/sources" in banner
    assert "NONAKTIF" in banner


def test_format_sources():
    """Verify source references format includes ID, category, similarity, rank."""
    sources = [
        SourceReference(
            document_id="FAQ001",
            category="layanan",
            rank=1,
            similarity=0.9234,
            cosine_distance=0.0766,
        )
    ]
    formatted = format_sources(sources)
    assert "[FAQ001]" in formatted
    assert "Kategori: layanan" in formatted
    assert "0.92" in formatted
    assert "#1" in formatted


def test_format_sources_empty():
    """Verify format sources handles empty list cleanly."""
    formatted = format_sources([])
    assert "Tidak ada dokumen referensi spesifik" in formatted


# ---------------------------------------------------------------------------
# 2. Interactive Chat Tests
# ---------------------------------------------------------------------------
def test_interactive_chat_accepts_multiple_questions(capsys):
    """Verify interactive mode handles multiple questions and calls pipeline.answer each time."""
    pipeline = make_mock_pipeline()
    app = CLIApp(pipeline=pipeline, show_sources=False)

    inputs = [
        "Apa saja layanannya?",
        "Berapa tarifnya?",
        "/exit",
    ]
    with patch("builtins.input", side_effect=inputs):
        exit_code = app.run_interactive()

    assert exit_code == 0
    assert pipeline.answer.call_count == 2
    pipeline.answer.assert_any_call(query="Apa saja layanannya?")
    pipeline.answer.assert_any_call(query="Berapa tarifnya?")

    captured = capsys.readouterr().out
    assert "Disuruhsuruh >" in captured
    assert "Sampai jumpa!" in captured


def test_exit_and_quit_commands():
    """Verify /exit and /quit terminate the session cleanly."""
    for exit_cmd in ["/exit", "/quit", "/EXIT", "/QUIT"]:
        pipeline = make_mock_pipeline()
        app = CLIApp(pipeline=pipeline)
        with patch("builtins.input", side_effect=[exit_cmd]):
            exit_code = app.run_interactive()
        assert exit_code == 0
        pipeline.answer.assert_not_called()


def test_keyboard_interrupt_and_eof_terminate_cleanly():
    """Verify KeyboardInterrupt and EOFError exit cleanly with code 0."""
    pipeline = make_mock_pipeline()
    app = CLIApp(pipeline=pipeline)

    with patch("builtins.input", side_effect=KeyboardInterrupt):
        assert app.run_interactive() == 0

    with patch("builtins.input", side_effect=EOFError):
        assert app.run_interactive() == 0


def test_interactive_toggle_sources(capsys):
    """Verify /sources toggles source reference display in interactive mode."""
    pipeline = make_mock_pipeline()
    app = CLIApp(pipeline=pipeline, show_sources=False)

    inputs = [
        "/sources",
        "Pertanyaan pertama",
        "/exit",
    ]
    with patch("builtins.input", side_effect=inputs):
        app.run_interactive()

    captured = capsys.readouterr().out
    assert "[Tampilan sumber referensi: AKTIF]" in captured
    assert "Sumber Referensi:" in captured
    assert "[FAQ001]" in captured


def test_interactive_error_allows_continuation(capsys):
    """Verify that an error on one question does not crash the interactive session."""
    pipeline = make_mock_pipeline()
    pipeline.answer.side_effect = [
        RAGGenerationError("API quota exceeded"),
        make_mock_rag_response(answer="Jawaban berhasil setelah retry."),
        make_mock_rag_response(),
    ]
    app = CLIApp(pipeline=pipeline)

    inputs = [
        "Pertanyaan gagal",
        "Pertanyaan berhasil",
        "/exit",
    ]
    with patch("builtins.input", side_effect=inputs):
        exit_code = app.run_interactive()

    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "Kendala pembuatan jawaban AI" in captured
    assert "Jawaban berhasil setelah retry." in captured


def test_interactive_unavailable_error_handling(capsys):
    """Verify that an HTTP 503 RAGUnavailableError produces a polite Indonesian error and allows continuation."""
    pipeline = make_mock_pipeline()
    pipeline.answer.side_effect = [
        RAGUnavailableError("Gemini service temporarily unavailable: 503 UNAVAILABLE"),
        make_mock_rag_response(answer="Jawaban berhasil pada pertanyaan berikutnya."),
    ]
    app = CLIApp(pipeline=pipeline)

    inputs = [
        "Pertanyaan saat server sibuk",
        "Pertanyaan setelah pulih",
        "/exit",
    ]
    with patch("builtins.input", side_effect=inputs):
        exit_code = app.run_interactive()

    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "Layanan AI sedang mengalami kendala sementara (kapasitas penuh / overload)" in captured
    assert "Silakan coba beberapa saat lagi." in captured
    assert "Jawaban berhasil pada pertanyaan berikutnya." in captured


# ---------------------------------------------------------------------------
# 3. One-Shot Query Tests
# ---------------------------------------------------------------------------
def test_one_shot_query_success(capsys):
    """Verify one-shot query runs single question and outputs answer."""
    pipeline = make_mock_pipeline()
    app = CLIApp(pipeline=pipeline, show_sources=False)

    exit_code = app.run_one_shot("Bagaimana cara pesan?")
    assert exit_code == 0
    pipeline.answer.assert_called_once_with(query="Bagaimana cara pesan?")

    captured = capsys.readouterr().out
    assert "Disuruhsuruh >" in captured
    assert "Antar Barang dan Titip Beli" in captured
    assert "Sumber Referensi:" not in captured


def test_one_shot_query_with_sources(capsys):
    """Verify one-shot query displays sources when show_sources=True."""
    pipeline = make_mock_pipeline()
    app = CLIApp(pipeline=pipeline, show_sources=True)

    exit_code = app.run_one_shot("Bagaimana cara pesan?")
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "Sumber Referensi:" in captured
    assert "[FAQ001]" in captured


def test_one_shot_empty_query_error(capsys):
    """Verify empty query in one-shot mode returns error exit code."""
    pipeline = make_mock_pipeline()
    app = CLIApp(pipeline=pipeline)

    assert app.run_one_shot("") == 1
    assert app.run_one_shot("   ") == 1
    pipeline.answer.assert_not_called()


def test_one_shot_provider_error(capsys):
    """Verify one-shot mode exits with code 1 on pipeline error."""
    pipeline = make_mock_pipeline()
    pipeline.answer.side_effect = RAGRetrievalError("ChromaDB connection broken")
    app = CLIApp(pipeline=pipeline)

    exit_code = app.run_one_shot("Pertanyaan")
    assert exit_code == 1
    captured = capsys.readouterr().err
    assert "Kendala pencarian dokumen" in captured


def test_one_shot_unavailable_error(capsys):
    """Verify one-shot mode exits with code 1 and outputs overload message on RAGUnavailableError."""
    pipeline = make_mock_pipeline()
    pipeline.answer.side_effect = RAGUnavailableError("Gemini service temporarily unavailable: 503 UNAVAILABLE")
    app = CLIApp(pipeline=pipeline)

    exit_code = app.run_one_shot("Pertanyaan saat overload")
    assert exit_code == 1
    captured = capsys.readouterr().err
    assert "Layanan AI sedang mengalami kendala sementara (kapasitas penuh / overload)" in captured
    assert "Silakan coba beberapa saat lagi." in captured


# ---------------------------------------------------------------------------
# 4. Initialization and Preflight Collection Checks
# ---------------------------------------------------------------------------
# 4. Initialization and Preflight Collection Checks
# ---------------------------------------------------------------------------
def test_verify_knowledge_base_indexed_success():
    """Verify preflight check passes when collection exists and is not empty."""
    from disuruhsuruh_rag.vector_store.collection import generate_collection_name

    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    expected_col_name = generate_collection_name(
        provider_name=mock_emb.provider_name,
        model_name=mock_emb.model_name,
        dimensions=mock_emb.dimensions,
    )

    mock_store = MagicMock()
    mock_store.resolve_collection_name.return_value = expected_col_name
    mock_store.collection_exists.return_value = True
    mock_store.get_collection_count.return_value = 9

    col_name = verify_knowledge_base_indexed(mock_store, mock_emb)
    assert col_name == expected_col_name


def test_verify_knowledge_base_indexed_missing_collection():
    """Verify preflight check raises CollectionNotIndexedError when collection is absent."""
    mock_store = MagicMock()
    mock_store.resolve_collection_name.return_value = "disuruhsuruh_active"
    mock_store.collection_exists.return_value = False

    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    with pytest.raises(CollectionNotIndexedError, match="Pangkalan pengetahuan belum diindeks"):
        verify_knowledge_base_indexed(mock_store, mock_emb)


def test_verify_knowledge_base_indexed_empty_collection():
    """Verify preflight check raises CollectionNotIndexedError when count is 0."""
    mock_emb = MagicMock()
    mock_emb.provider_name = "gemini"
    mock_emb.model_name = "gemini-embedding-001"
    mock_emb.dimensions = 3072

    mock_store = MagicMock()
    mock_store.resolve_collection_name.return_value = "disuruhsuruh_active"
    mock_store.collection_exists.return_value = True
    mock_store.get_collection_count.return_value = 0

    with pytest.raises(CollectionNotIndexedError, match="kosong"):
        verify_knowledge_base_indexed(mock_store, mock_emb)


def test_cli_initialization_does_not_trigger_indexing():
    """Verify CLI initialization NEVER calls index_knowledge_base."""
    with patch("disuruhsuruh_rag.service.initialization.create_embedding_provider"), \
         patch("disuruhsuruh_rag.service.initialization.create_vector_store"), \
         patch("disuruhsuruh_rag.service.initialization.verify_knowledge_base_indexed"), \
         patch("disuruhsuruh_rag.service.initialization.RetrievalEngine"), \
         patch("disuruhsuruh_rag.service.initialization.create_llm_provider"), \
         patch("disuruhsuruh_rag.indexing.pipeline.index_knowledge_base") as mock_index:

        initialize_rag_pipeline(check_collection=True)
        mock_index.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Main CLI Entrypoint Tests
# ---------------------------------------------------------------------------
def test_main_one_shot_positional_arg(capsys):
    """Verify main() handles positional query string."""
    mock_pipeline = make_mock_pipeline()
    with patch("disuruhsuruh_rag.cli.main.initialize_rag_pipeline", return_value=mock_pipeline):
        exit_code = main(["Apa itu Disuruhsuruh?"])
        assert exit_code == 0
        mock_pipeline.answer.assert_called_once_with(query="Apa itu Disuruhsuruh?")
        captured = capsys.readouterr().out
        assert "Disuruhsuruh >" in captured


def test_main_one_shot_flag_arg(capsys):
    """Verify main() handles --query flag."""
    mock_pipeline = make_mock_pipeline()
    with patch("disuruhsuruh_rag.cli.main.initialize_rag_pipeline", return_value=mock_pipeline):
        exit_code = main(["--query", "Layanan bersih rumah?"])
        assert exit_code == 0
        mock_pipeline.answer.assert_called_once_with(query="Layanan bersih rumah?")


def test_main_missing_collection_readable_error(capsys):
    """Verify main() prints readable message and exits with 1 when collection is missing."""
    with patch(
        "disuruhsuruh_rag.cli.main.initialize_rag_pipeline",
        side_effect=CollectionNotIndexedError("Koleksi belum diindeks. Jalankan --index"),
    ):
        exit_code = main(["Pertanyaan"])
        assert exit_code == 1
        captured = capsys.readouterr().err
        assert "Koleksi belum diindeks" in captured


def test_main_explicit_index_flag(capsys):
    """Verify main() with --index calls index_knowledge_base and prints summary."""
    mock_result = IndexingResult(
        collection_name="disuruhsuruh_kb_gemini",
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=3072,
        faq_entries_count=9,
        documents_count=9,
        indexed_records_count=9,
        batch_size=16,
        force_reindex=False,
        success=True,
        duration_seconds=1.23,
    )
    with patch("disuruhsuruh_rag.cli.main.index_knowledge_base", return_value=mock_result) as mock_index:
        exit_code = main(["--index"])
        assert exit_code == 0
        mock_index.assert_called_once_with(force_reindex=False)
        captured = capsys.readouterr().out
        assert "Pengindeksan berhasil!" in captured
        assert "disuruhsuruh_kb_gemini" in captured
        assert "9" in captured


def test_main_explicit_force_reindex_flag(capsys):
    """Verify main() with --force-reindex calls index_knowledge_base with force_reindex=True."""
    mock_result = IndexingResult(
        collection_name="disuruhsuruh_kb_gemini",
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=3072,
        faq_entries_count=9,
        documents_count=9,
        indexed_records_count=9,
        batch_size=16,
        force_reindex=True,
        success=True,
        duration_seconds=2.15,
    )
    with patch("disuruhsuruh_rag.cli.main.index_knowledge_base", return_value=mock_result) as mock_index:
        exit_code = main(["--force-reindex"])
        assert exit_code == 0
        mock_index.assert_called_once_with(force_reindex=True)
        captured = capsys.readouterr().out
        assert "Pengindeksan berhasil!" in captured


def test_main_explicit_kb_format_and_path_forwarded(capsys):
    """Verify --kb-format and --kb-path are forwarded only when explicitly provided."""
    mock_result = IndexingResult(
        collection_name="disuruhsuruh_kb_gemini",
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=3072,
        faq_entries_count=None,
        documents_count=2,
        indexed_records_count=2,
        batch_size=16,
        force_reindex=True,
        success=True,
        duration_seconds=1.10,
    )
    with patch("disuruhsuruh_rag.cli.main.index_knowledge_base", return_value=mock_result) as mock_index:
        exit_code = main(["--force-reindex", "--kb-format", "document", "--kb-path", "data/kb.json"])
        assert exit_code == 0
        mock_index.assert_called_once_with(
            force_reindex=True,
            kb_format="document",
            knowledge_base_path="data/kb.json",
        )
        captured = capsys.readouterr().out
        assert "Pengindeksan berhasil!" in captured
        assert "2" in captured


def test_main_explicit_kb_format_without_path(capsys):
    """Verify --kb-format alone does not inject knowledge_base_path."""
    mock_result = IndexingResult(
        collection_name="disuruhsuruh_kb_gemini",
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=3072,
        faq_entries_count=9,
        documents_count=9,
        indexed_records_count=9,
        batch_size=16,
        force_reindex=False,
        success=True,
        duration_seconds=1.05,
    )
    with patch("disuruhsuruh_rag.cli.main.index_knowledge_base", return_value=mock_result) as mock_index:
        exit_code = main(["--index", "--kb-format", "faq"])
        assert exit_code == 0
        mock_index.assert_called_once_with(force_reindex=False, kb_format="faq")


def test_main_repeated_kb_path_forwards_knowledge_base_paths(capsys):
    """Verify repeated --kb-path forwards knowledge_base_paths list for multi-source indexing."""
    mock_result = IndexingResult(
        collection_name="disuruhsuruh_kb_gemini",
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=3072,
        faq_entries_count=None,
        documents_count=29,
        indexed_records_count=29,
        batch_size=16,
        force_reindex=True,
        success=True,
        duration_seconds=2.50,
    )
    with patch("disuruhsuruh_rag.cli.main.index_knowledge_base", return_value=mock_result) as mock_index:
        exit_code = main([
            "--force-reindex",
            "--kb-format",
            "document",
            "--kb-path",
            "data/knowledge_base/business_kb.json",
            "--kb-path",
            "data/knowledge_base/website_kb.json",
        ])
        assert exit_code == 0
        mock_index.assert_called_once_with(
            force_reindex=True,
            kb_format="document",
            knowledge_base_paths=[
                "data/knowledge_base/business_kb.json",
                "data/knowledge_base/website_kb.json",
            ],
        )
        captured = capsys.readouterr().out
        assert "29" in captured


def test_main_repeated_kb_path_with_faq_format_fails_cleanly(capsys):
    """Verify repeated --kb-path with faq format fails with exit code 1."""
    exit_code = main([
        "--index",
        "--kb-format",
        "faq",
        "--kb-path",
        "data/a.json",
        "--kb-path",
        "data/b.json",
    ])
    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Multiple knowledge base paths are not supported" in err


