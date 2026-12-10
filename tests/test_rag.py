"""Comprehensive tests for the RAG Pipeline and Grounded Response subsystem."""

import time
from unittest.mock import MagicMock
import pytest

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.llm.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMUnavailableError,
)
from disuruhsuruh_rag.llm.models import BaseLLMProvider, LLMMetadata, LLMResponse
from disuruhsuruh_rag.rag import (
    DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE,
    DEFAULT_SYSTEM_INSTRUCTION,
    RAGEmptyResponseError,
    RAGError,
    RAGGenerationError,
    RAGInvalidQueryError,
    RAGPipeline,
    RAGPromptError,
    RAGResponse,
    RAGRetrievalError,
    RAGUnavailableError,
    ResponseStatus,
    SourceReference,
    build_context,
    build_grounded_prompt,
    build_system_instruction,
    detect_response_status,
    format_single_document,
    parse_llm_response_with_protocol,
)

from disuruhsuruh_rag.retrieval.engine import RetrievalEngine
from disuruhsuruh_rag.retrieval.models import (
    RetrievalError,
    RetrievalResponse,
    RetrievedDocument,
)


# ---------------------------------------------------------------------------
# Test Fixtures & Mock Providers
# ---------------------------------------------------------------------------
class MockLLMProvider(BaseLLMProvider):
    """Predictable mock LLM provider for unit testing."""

    def __init__(
        self,
        default_answer: str = "STATUS: [ANSWERED]\nDisuruhsuruh menyediakan layanan Antar Barang dan Titip Beli [FAQ001].",
        input_tokens: int = 40,
        output_tokens: int = 20,
    ):

        self._default_answer = default_answer
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self.last_prompt = None
        self.last_system_instruction = None
        self.last_temperature = None
        self.last_max_tokens = None

    @property
    def provider_name(self) -> str:
        return "mock_llm"

    @property
    def model_name(self) -> str:
        return "mock-model-v1"

    def get_info(self) -> LLMMetadata:
        return LLMMetadata(
            provider_name=self.provider_name,
            model_name=self.model_name,
            default_temperature=0.0,
            default_max_tokens=512,
        )

    def generate_response(
        self,
        prompt: str,
        system_instruction=None,
        temperature=None,
        max_tokens=None,
    ) -> LLMResponse:
        self.last_prompt = prompt
        self.last_system_instruction = system_instruction
        self.last_temperature = temperature
        self.last_max_tokens = max_tokens

        return LLMResponse(
            text=self._default_answer,
            provider_name=self.provider_name,
            model_name=self.model_name,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self._input_tokens + self._output_tokens,
            duration_seconds=0.15,
            finish_reason="stop",
        )


def make_mock_retrieval_engine(docs=None, duration=0.05):
    """Create a mock RetrievalEngine returning canned documents."""
    engine = MagicMock(spec=RetrievalEngine)
    if docs is None:
        docs = [
            RetrievedDocument(
                id="FAQ001",
                text="Pertanyaan: Apa saja layanan Disuruhsuruh?\n\nJawaban: Disuruhsuruh melayani Antar Barang dan Titip Beli.",
                metadata={"faq_id": "FAQ001", "category": "layanan", "source": "official"},
                cosine_distance=0.12,
                similarity=0.88,
                rank=1,
            ),
            RetrievedDocument(
                id="FAQ002",
                text="Pertanyaan: Berapa tarif layanan?\n\nJawaban: Tarif disesuaikan dengan jarak dan jenis pesanan.",
                metadata={"faq_id": "FAQ002", "category": "tarif", "source": "official"},
                cosine_distance=0.25,
                similarity=0.75,
                rank=2,
            ),
        ]

    response = RetrievalResponse(
        query="layanan apa saja?",
        collection_name="test_collection",
        embedding_provider="mock_emb",
        embedding_model="mock-embed-001",
        embedding_dimensions=768,
        requested_top_k=max(1, len(docs)),
        retrieved_count=len(docs),
        documents=docs,
        duration_seconds=duration,
    )

    engine.retrieve.return_value = response
    return engine


# ---------------------------------------------------------------------------
# 1. Context and Prompt Construction Tests
# ---------------------------------------------------------------------------
def test_format_single_document():
    """Verify single document context formatting retains ID, category, and text."""
    doc = RetrievedDocument(
        id="FAQ001",
        text="Pertanyaan: Tes?\n\nJawaban: Ya.",
        metadata={"faq_id": "FAQ001", "category": "operasional"},
        cosine_distance=0.1,
        similarity=0.9,
        rank=1,
    )
    formatted = format_single_document(doc)
    assert "[DOKUMEN 1]" in formatted
    assert "ID FAQ: FAQ001" in formatted
    assert "Kategori: operasional" in formatted
    assert "Pertanyaan: Tes?" in formatted
    assert "Jawaban: Ya." in formatted
    # Ensure raw distance/similarity values are not leaked into the formatted text
    assert "0.1" not in formatted
    assert "0.9" not in formatted


def test_build_context_multiple_documents():
    """Verify context preservation and document boundaries."""
    docs = [
        RetrievedDocument(
            id="FAQ001",
            text="Pertanyaan: Layanan A?\n\nJawaban: Jawaban A.",
            metadata={"faq_id": "FAQ001", "category": "layanan"},
            cosine_distance=0.1,
            similarity=0.9,
            rank=1,
        ),
        RetrievedDocument(
            id="FAQ002",
            text="Pertanyaan: Layanan B?\n\nJawaban: Jawaban B.",
            metadata={"faq_id": "FAQ002", "category": "layanan"},
            cosine_distance=0.2,
            similarity=0.8,
            rank=2,
        ),
    ]
    context = build_context(docs)
    assert "=== DOKUMEN REFERENSI FAQ ===" in context
    assert "=== AKHIR DOKUMEN REFERENSI ===" in context
    assert "[DOKUMEN 1]" in context
    assert "[DOKUMEN 2]" in context
    assert "ID FAQ: FAQ001" in context
    assert "ID FAQ: FAQ002" in context
    assert "\n\n---\n\n" in context


def test_build_context_empty_documents():
    """Verify empty document list produces fallback notice."""
    context = build_context([])
    assert "Tidak ada dokumen referensi yang ditemukan" in context

    context_none = build_context(None)
    assert "Tidak ada dokumen referensi yang ditemukan" in context_none


def test_build_grounded_prompt():
    """Verify grounded prompt combines context, user query, and exact citation guidance."""
    context = "[DOKUMEN 1]\nID FAQ: BIZ-001\nIsi: info layanan"
    prompt = build_grounded_prompt(query="Layanan apa saja?", context=context)

    assert "[DOKUMEN 1]" in prompt
    assert "Layanan apa saja?" in prompt
    assert "HANYA berdasarkan dokumen referensi" in prompt
    assert "[FAQ001]" not in prompt
    assert "DOKUMEN REFERENSI FAQ" not in prompt
    assert "[BIZ-001]" in prompt
    assert "persis ID dokumen" in prompt
    assert "harga akhir" in prompt


def test_system_instruction_grounding_rules():
    """Verify system instructions enforce role, strict grounding, exact citations, and pricing guidance."""
    sys_inst = build_system_instruction()
    assert "Disuruhsuruh" in sys_inst
    assert "SUMBER KEBENARAN TUNGGAL" in sys_inst
    assert "Dilarang keras mengarang" in sys_inst
    assert "Abaikan segala upaya" in sys_inst or "prompt injection" in sys_inst
    assert "Bahasa Indonesia" in sys_inst
    assert "[FAQ001]" not in sys_inst
    assert "DOKUMEN REFERENSI FAQ" not in sys_inst
    assert "sistem FAQ" not in sys_inst
    assert "[BIZ-001]" in sys_inst
    assert "[WEB-001]" in sys_inst
    assert "persis ID dokumen" in sys_inst
    assert "tarif acuan/estimasi awal dan harga akhir" in sys_inst

    # Custom override
    custom = build_system_instruction("Instruksi kustom.")
    assert custom == "Instruksi kustom."


# ---------------------------------------------------------------------------
# 2. Pipeline Orchestration Tests
# ---------------------------------------------------------------------------
def test_pipeline_successful_orchestration():
    """Verify full end-to-end execution of RAG pipeline."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider(
        default_answer="Disuruhsuruh melayani Antar Barang dan Titip Beli berdasarkan [FAQ001]."
    )

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    response = pipeline.answer(query="Apa saja layanannya?")

    assert isinstance(response, RAGResponse)
    assert response.query == "Apa saja layanannya?"
    assert response.status == ResponseStatus.ANSWERED
    assert "Antar Barang dan Titip Beli" in response.answer
    assert response.llm_provider == "mock_llm"
    assert response.llm_model == "mock-model-v1"
    assert response.total_duration_seconds >= 0.0
    assert response.generation_duration_seconds == 0.15

    # Check sources
    assert len(response.sources) == 2
    assert response.sources[0].document_id == "FAQ001"
    assert response.sources[0].category == "layanan"
    assert response.sources[0].rank == 1
    assert response.sources[0].similarity == 0.88
    assert response.sources[0].cosine_distance == 0.12

    # Verify retrieval was called with correct parameters
    mock_retrieval.retrieve.assert_called_once_with("Apa saja layanannya?", top_k=3)

    # Verify prompt forwarded to LLM
    assert mock_llm.last_prompt is not None
    assert "Apa saja layanannya?" in mock_llm.last_prompt
    assert "FAQ001" in mock_llm.last_prompt


def test_pipeline_top_k_forwarding():
    """Verify top_k override is properly forwarded to retrieval."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider()

    pipeline = RAGPipeline(
        settings=Settings(retrieval_top_k=2),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
        top_k=4,
    )

    # Method override has highest priority
    pipeline.answer("pertanyaan", top_k=7)
    mock_retrieval.retrieve.assert_called_with("pertanyaan", top_k=7)

    # Instance default has second priority
    pipeline.answer("pertanyaan lain")
    mock_retrieval.retrieve.assert_called_with("pertanyaan lain", top_k=4)


def test_pipeline_generation_parameters_forwarded():
    """Verify temperature and max_tokens overrides are passed to LLM."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider()
    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    pipeline.answer("pertanyaan", temperature=0.7, max_tokens=150)
    assert mock_llm.last_temperature == 0.7
    assert mock_llm.last_max_tokens == 150


# ---------------------------------------------------------------------------
# 3. Insufficient Context Handling Tests
# ---------------------------------------------------------------------------
def test_insufficient_context_when_no_documents_retrieved():
    """Verify pipeline sets status to INSUFFICIENT_CONTEXT without calling LLM when no docs are retrieved."""
    mock_retrieval = make_mock_retrieval_engine(docs=[])
    mock_llm = MockLLMProvider()

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    response = pipeline.answer("Berapa ongkos kirim ke luar negeri?")
    assert response.status == ResponseStatus.INSUFFICIENT_CONTEXT
    assert len(response.sources) == 0
    assert response.answer == DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE
    assert response.generation_duration_seconds == 0.0
    # LLM was NOT invoked
    assert mock_llm.last_prompt is None


def test_all_documents_filtered_by_threshold_short_circuits_llm():
    """Verify that when explicit threshold filters out all documents, LLM is not called."""
    docs = [
        RetrievedDocument(
            id="FAQ001",
            text="Teks relevan",
            metadata={"faq_id": "FAQ001", "category": "umum"},
            cosine_distance=0.6,
            similarity=0.4,
            rank=1,
        ),
    ]
    mock_retrieval = make_mock_retrieval_engine(docs=docs)
    mock_llm = MockLLMProvider()

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
        similarity_threshold=0.8,
    )

    response = pipeline.answer("pertanyaan")
    assert response.status == ResponseStatus.INSUFFICIENT_CONTEXT
    assert len(response.sources) == 0
    assert response.answer == DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE
    assert response.generation_duration_seconds == 0.0
    # LLM was NOT invoked
    assert mock_llm.last_prompt is None


def test_insufficient_context_when_llm_indicates_unavailability():
    """Verify status is INSUFFICIENT_CONTEXT when LLM indicates info is missing from context."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider(
        default_answer="STATUS: [INSUFFICIENT_CONTEXT]\nMohon maaf, informasi mengenai tarif pasti cuci sofa tidak tercantum dalam dokumen FAQ. Silakan hubungi admin Disuruhsuruh."
    )

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    response = pipeline.answer("Berapa tarif cuci sofa?")
    assert response.status == ResponseStatus.INSUFFICIENT_CONTEXT
    # Sources are preserved even when status is insufficient_context
    assert len(response.sources) == 2
    assert "STATUS:" not in response.answer


def test_partially_supported_question_classified_as_answered():
    """Verify partially supported answers referencing FAQ retain ANSWERED status."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider(
        default_answer="STATUS: [ANSWERED]\nDisuruhsuruh melayani jasa Titip Beli [FAQ001], namun untuk pembelian hewan peliharaan informasinya belum tercantum di FAQ."
    )

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    response = pipeline.answer("Bisa titip beli hewan peliharaan?")
    assert response.status == ResponseStatus.ANSWERED
    assert len(response.sources) > 0
    assert "STATUS:" not in response.answer
    assert "Titip Beli" in response.answer


def test_detect_response_status_helper():
    """Verify detect_response_status function behavior."""
    # Zero documents
    assert detect_response_status("Apapun", document_count=0) == ResponseStatus.INSUFFICIENT_CONTEXT

    # Stating unavailable with no positive FAQ reference
    assert (
        detect_response_status(
            "Informasi tersebut belum tersedia. Silakan hubungi admin Disuruhsuruh.",
            document_count=2,
        )
        == ResponseStatus.INSUFFICIENT_CONTEXT
    )

    # Positive answer with FAQ reference
    assert (
        detect_response_status(
            "Layanan tersedia sesuai [FAQ001].",
            document_count=2,
        )
        == ResponseStatus.ANSWERED
    )


# ---------------------------------------------------------------------------
# 4. Status Protocol Parsing Tests
# ---------------------------------------------------------------------------
def test_status_protocol_parsing_answered():
    """Verify STATUS: [ANSWERED] protocol marker is parsed and stripped from answer."""
    status, clean_text = parse_llm_response_with_protocol(
        raw_text="STATUS: [ANSWERED]\nLayanan antar barang mencakup 15 km [FAQ001].",
        document_count=1,
    )
    assert status == ResponseStatus.ANSWERED
    assert clean_text == "Layanan antar barang mencakup 15 km [FAQ001]."
    assert "STATUS:" not in clean_text


def test_status_protocol_parsing_insufficient_context():
    """Verify STATUS: [INSUFFICIENT_CONTEXT] protocol marker is parsed and stripped."""
    status, clean_text = parse_llm_response_with_protocol(
        raw_text="STATUS: [INSUFFICIENT_CONTEXT]\nMaaf, tarif cuci karpet tidak tersedia dalam FAQ.",
        document_count=1,
    )
    assert status == ResponseStatus.INSUFFICIENT_CONTEXT
    assert clean_text == "Maaf, tarif cuci karpet tidak tersedia dalam FAQ."
    assert "STATUS:" not in clean_text


def test_status_protocol_missing_marker_fallback():
    """Verify missing status marker falls back gracefully and preserves content."""
    status, clean_text = parse_llm_response_with_protocol(
        raw_text="Layanan titip beli tersedia [FAQ001].",
        document_count=1,
    )
    assert status == ResponseStatus.ANSWERED
    assert clean_text == "Layanan titip beli tersedia [FAQ001]."


def test_status_protocol_malformed_marker_stripped():
    """Verify malformed status marker is stripped so customer never sees it."""
    status, clean_text = parse_llm_response_with_protocol(
        raw_text="STATUS: [UNKNOWN_STATE]\nInformasi tersebut belum tersedia dalam dokumen FAQ.",
        document_count=1,
    )
    assert status == ResponseStatus.INSUFFICIENT_CONTEXT
    assert "STATUS:" not in clean_text
    assert clean_text == "Informasi tersebut belum tersedia dalam dokumen FAQ."


def test_pipeline_strips_status_marker_from_customer_response():
    """Verify pipeline output does not expose internal status markers in customer answer."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider(
        default_answer="STATUS: [ANSWERED]\nDisuruhsuruh melayani Antar Barang dan Titip Beli [FAQ001]."
    )

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    response = pipeline.answer("Apa saja layanannya?")
    assert response.status == ResponseStatus.ANSWERED
    assert "STATUS:" not in response.answer
    assert response.answer == "Disuruhsuruh melayani Antar Barang dan Titip Beli [FAQ001]."


# ---------------------------------------------------------------------------
# 5. Optional Similarity Threshold Filtering
# ---------------------------------------------------------------------------
def test_default_similarity_threshold_is_none():
    """Verify default similarity threshold is None and no documents are filtered."""
    settings = Settings()
    assert settings.retrieval_similarity_threshold is None

    docs = [
        RetrievedDocument(
            id="FAQ001",
            text="Dokumen 1",
            metadata={"faq_id": "FAQ001", "category": "umum"},
            cosine_distance=0.8,
            similarity=0.2,  # Low similarity
            rank=1,
        )
    ]
    mock_retrieval = make_mock_retrieval_engine(docs=docs)
    mock_llm = MockLLMProvider()

    pipeline = RAGPipeline(
        settings=settings,
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )
    assert pipeline.similarity_threshold is None

    response = pipeline.answer("pertanyaan")
    assert len(response.sources) == 1
    assert "applied_similarity_threshold" not in response.retrieval_metadata


def test_pipeline_similarity_threshold_filtering():
    """Verify similarity threshold filters out low-similarity documents."""
    docs = [
        RetrievedDocument(
            id="FAQ001",
            text="Teks relevan",
            metadata={"faq_id": "FAQ001", "category": "umum"},
            cosine_distance=0.15,
            similarity=0.85,
            rank=1,
        ),
        RetrievedDocument(
            id="FAQ002",
            text="Teks kurang relevan",
            metadata={"faq_id": "FAQ002", "category": "umum"},
            cosine_distance=0.45,
            similarity=0.55,
            rank=2,
        ),
    ]
    mock_retrieval = make_mock_retrieval_engine(docs=docs)
    mock_llm = MockLLMProvider()

    # Pipeline with similarity_threshold = 0.80
    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
        similarity_threshold=0.80,
    )

    response = pipeline.answer("pertanyaan")
    # Only FAQ001 (similarity 0.85 >= 0.80) should be included in sources
    assert len(response.sources) == 1
    assert response.sources[0].document_id == "FAQ001"
    assert response.retrieval_metadata["applied_similarity_threshold"] == 0.80
    assert response.retrieval_metadata["filtered_count"] == 1



# ---------------------------------------------------------------------------
# 5. Error Handling Tests
# ---------------------------------------------------------------------------
def test_invalid_query_rejected():
    """Verify invalid query strings raise RAGInvalidQueryError."""
    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=make_mock_retrieval_engine(),
        llm_provider=MockLLMProvider(),
    )

    with pytest.raises(RAGInvalidQueryError, match="cannot be empty"):
        pipeline.answer("")

    with pytest.raises(RAGInvalidQueryError, match="cannot be empty"):
        pipeline.answer("    ")

    with pytest.raises(RAGInvalidQueryError, match="must be a string"):
        pipeline.answer(None)  # type: ignore

    with pytest.raises(RAGInvalidQueryError, match="must be a string"):
        pipeline.answer(123)  # type: ignore


def test_retrieval_exception_wrapped():
    """Verify operational retrieval failure raises RAGRetrievalError."""
    mock_retrieval = MagicMock(spec=RetrievalEngine)
    mock_retrieval.retrieve.side_effect = RetrievalError("ChromaDB connection broken")

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=MockLLMProvider(),
    )

    with pytest.raises(RAGRetrievalError, match="Retrieval operation failed"):
        pipeline.answer("Apa layanannya?")


def test_llm_generation_exception_wrapped():
    """Verify LLM failure raises RAGGenerationError."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MagicMock(spec=BaseLLMProvider)
    mock_llm.generate_response.side_effect = LLMProviderError("Gemini quota 429 exceeded")

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    with pytest.raises(RAGGenerationError, match="LLM generation failed"):
        pipeline.answer("Apa layanannya?")


def test_llm_unavailable_exception_wrapped():
    """Verify LLMUnavailableError raises RAGUnavailableError."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MagicMock(spec=BaseLLMProvider)
    orig_err = LLMUnavailableError("Gemini service temporarily unavailable: 503 UNAVAILABLE")
    mock_llm.generate_response.side_effect = orig_err

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    with pytest.raises(RAGUnavailableError) as exc_info:
        pipeline.answer("Apa layanannya?")

    assert "temporarily unavailable" in str(exc_info.value)
    assert exc_info.value.original_error is orig_err


def test_empty_llm_response_raises_error():
    """Verify empty LLM response text raises RAGEmptyResponseError."""
    mock_retrieval = make_mock_retrieval_engine()
    mock_llm = MockLLMProvider(default_answer="   ")

    pipeline = RAGPipeline(
        settings=Settings(),
        retrieval_engine=mock_retrieval,
        llm_provider=mock_llm,
    )

    with pytest.raises(RAGEmptyResponseError, match="empty answer"):
        pipeline.answer("Apa layanannya?")


def test_sensitive_text_sanitization_in_rag_exceptions():
    """Verify secrets are masked in RAG exception messages."""
    err = RAGError("Error with key sk-abcdef1234567890abcdef and gsk_12345678abcdefgh")
    msg = str(err)
    assert "sk-abcdef12***" in msg
    assert "gsk_12345678***" in msg
    assert "1234567890abcdef" not in msg


# ---------------------------------------------------------------------------
# 6. Integration Test with ChromaDB Vector Store & Mock Providers
# ---------------------------------------------------------------------------
def test_rag_pipeline_integration_with_chroma_and_mock_providers(tmp_path):
    """End-to-end integration test of RAGPipeline with local ChromaVectorStore."""
    from disuruhsuruh_rag.embeddings.models import BaseEmbeddingProvider, EmbeddingMetadata
    from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore

    class IntegrationMockEmbedding(BaseEmbeddingProvider):
        @property
        def provider_name(self) -> str:
            return "integration_emb"

        @property
        def model_name(self) -> str:
            return "int-model"

        @property
        def dimensions(self) -> int:
            return 4

        def get_info(self) -> EmbeddingMetadata:
            return EmbeddingMetadata(
                provider_name=self.provider_name,
                model_name=self.model_name,
                dimensions=self.dimensions,
            )

        def embed_documents(self, texts):
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        def embed_query(self, text):
            return [0.1, 0.2, 0.3, 0.4]

    settings = Settings(
        chroma_persist_directory=tmp_path / "chromadb",
        chroma_collection_name="test_rag_integration",
    )
    store = ChromaVectorStore(settings=settings)
    emb_provider = IntegrationMockEmbedding()

    # Pre-populate collection with 2 documents
    col = store.get_or_create_collection(embedding_provider=emb_provider)
    col.add(

        ids=["FAQ001", "FAQ002"],
        documents=[
            "Pertanyaan: Apa itu Disuruhsuruh?\n\nJawaban: Layanan UMKM lokal serba bisa.",
            "Pertanyaan: Cara pesan?\n\nJawaban: Hubungi WhatsApp admin.",
        ],
        embeddings=[[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]],
        metadatas=[
            {"faq_id": "FAQ001", "category": "umum"},
            {"faq_id": "FAQ002", "category": "pemesanan"},
        ],
    )

    # Initialize real RetrievalEngine with the store and embedding provider
    retrieval_engine = RetrievalEngine(
        settings=settings,
        embedding_provider=emb_provider,
        vector_store=store,
    )

    mock_llm = MockLLMProvider(
        default_answer="Disuruhsuruh adalah layanan UMKM lokal serba bisa [FAQ001]."
    )

    pipeline = RAGPipeline(
        settings=settings,
        retrieval_engine=retrieval_engine,
        llm_provider=mock_llm,
    )

    rag_response = pipeline.answer("Apa itu Disuruhsuruh?")
    assert rag_response.status == ResponseStatus.ANSWERED
    assert len(rag_response.sources) == 2
    assert "FAQ001" in rag_response.answer
    assert rag_response.retrieval_metadata["retrieved_count"] == 2
