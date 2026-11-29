"""Central RAG Pipeline orchestrating Retrieval and LLM Generation."""

import logging
import re
import time
from typing import List, Optional

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.llm.exceptions import LLMError, LLMUnavailableError
from disuruhsuruh_rag.llm.factory import create_llm_provider
from disuruhsuruh_rag.llm.models import BaseLLMProvider
from disuruhsuruh_rag.rag.context import build_context
from disuruhsuruh_rag.rag.exceptions import (
    RAGEmptyResponseError,
    RAGError,
    RAGGenerationError,
    RAGInvalidQueryError,
    RAGPromptError,
    RAGRetrievalError,
    RAGUnavailableError,
)
from disuruhsuruh_rag.rag.models import (
    RAGResponse,
    ResponseStatus,
    SourceReference,
)
from disuruhsuruh_rag.rag.prompt import (
    DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE,
    build_grounded_prompt,
    build_system_instruction,
)
from disuruhsuruh_rag.retrieval.engine import RetrievalEngine
from disuruhsuruh_rag.retrieval.models import (
    EmptyCollectionError,
    InvalidQueryError as RetrievalInvalidQueryError,
    RetrievalError,
    RetrievedDocument,
)

logger = logging.getLogger(__name__)

# Heuristic patterns identifying when the answer indicates context is insufficient
INSUFFICIENT_CONTEXT_PATTERNS = [
    r"informasi (?:tersebut )?(?:belum|tidak) tersedia",
    r"tidak tercantum dalam dokumen",
    r"tidak disebutkan dalam dokumen",
    r"tidak ditemukan dalam dokumen",
    r"tidak memiliki informasi",
    r"belum ada informasi",
    r"hubungi admin disuruhsuruh",
    r"silakan menghubungi admin",
]

STATUS_MARKER_REGEX = re.compile(
    r"^\s*STATUS:\s*\[?(ANSWERED|INSUFFICIENT_CONTEXT)\]?\s*",
    re.IGNORECASE | re.MULTILINE,
)
GENERIC_STATUS_LINE_REGEX = re.compile(
    r"^\s*STATUS:\s*.*(?:\r?\n|$)",
    re.IGNORECASE | re.MULTILINE,
)


def parse_llm_response_with_protocol(
    raw_text: str, document_count: int
) -> tuple[ResponseStatus, str]:
    """Parse and validate the response status protocol and separate customer-facing text.

    Protocol:
        The LLM begins with 'STATUS: [ANSWERED]' or 'STATUS: [INSUFFICIENT_CONTEXT]'.
        The status line is stripped so internal tokens are never displayed to customers.

    Fallback:
        If the status marker is missing or malformed, it logs a warning, cleans any
        rogue status prefix, and applies a conservative heuristic check.
    """
    if document_count == 0:
        clean = GENERIC_STATUS_LINE_REGEX.sub("", raw_text).strip()
        return ResponseStatus.INSUFFICIENT_CONTEXT, clean

    match = STATUS_MARKER_REGEX.search(raw_text)
    if match:
        raw_status = match.group(1).upper()
        # Strip the matched status marker line completely
        clean_text = STATUS_MARKER_REGEX.sub("", raw_text).strip()
        # Also clean any leftover STATUS lines if repeated
        clean_text = GENERIC_STATUS_LINE_REGEX.sub("", clean_text).strip()

        if raw_status == "ANSWERED":
            return ResponseStatus.ANSWERED, clean_text
        elif raw_status == "INSUFFICIENT_CONTEXT":
            return ResponseStatus.INSUFFICIENT_CONTEXT, clean_text

    # Missing or malformed marker: strip any rogue status marker line
    logger.warning("Missing or malformed status marker in LLM response: %r", raw_text[:60])
    clean_text = GENERIC_STATUS_LINE_REGEX.sub("", raw_text).strip()

    status = detect_response_status(clean_text, document_count=document_count)
    return status, clean_text


def detect_response_status(answer_text: str, document_count: int) -> ResponseStatus:
    """Classify whether the generated response answers the query or indicates insufficient context."""
    if document_count == 0:
        return ResponseStatus.INSUFFICIENT_CONTEXT

    normalized = answer_text.lower()

    # If the response explicitly states that info is missing/unavailable
    matches = [
        pattern for pattern in INSUFFICIENT_CONTEXT_PATTERNS
        if re.search(pattern, normalized)
    ]
    if matches:
        has_faq_ref = bool(re.search(r"\[faq\d+\]", normalized))
        # If no FAQ was referenced or it's primarily stating unavailability
        if not has_faq_ref and any(p in normalized for p in ["tidak tersedia", "belum tersedia", "tidak tercantum", "tidak ditemukan"]):
            return ResponseStatus.INSUFFICIENT_CONTEXT

    return ResponseStatus.ANSWERED



class RAGPipeline:
    """Central orchestrator for the Retrieval-Augmented Generation (RAG) pipeline."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        retrieval_engine: Optional[RetrievalEngine] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ):
        self._settings = settings or get_settings()

        # Allow dependency injection of retrieval engine
        if retrieval_engine is not None:
            self._retrieval_engine = retrieval_engine
        else:
            try:
                self._retrieval_engine = RetrievalEngine(settings=self._settings)
            except Exception as e:
                raise RAGRetrievalError(
                    f"Failed to initialize RetrievalEngine for RAG pipeline: {e}",
                    original_error=e,
                ) from e

        # Allow dependency injection of LLM provider
        if llm_provider is not None:
            self._llm_provider = llm_provider
        else:
            try:
                self._llm_provider = create_llm_provider(settings=self._settings)
            except Exception as e:
                raise RAGGenerationError(
                    f"Failed to initialize LLM provider for RAG pipeline: {e}",
                    original_error=e,
                ) from e

        self._top_k = top_k
        self._similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self._settings.retrieval_similarity_threshold
        )


    @property
    def settings(self) -> Settings:
        """The configuration instance used by this pipeline."""
        return self._settings

    @property
    def retrieval_engine(self) -> RetrievalEngine:
        """The active retrieval engine."""
        return self._retrieval_engine

    @property
    def llm_provider(self) -> BaseLLMProvider:
        """The active LLM provider."""
        return self._llm_provider

    @property
    def top_k(self) -> Optional[int]:
        """Default top_k documents to retrieve."""
        return self._top_k

    @property
    def similarity_threshold(self) -> Optional[float]:
        """Optional similarity threshold for filtering."""
        return self._similarity_threshold

    def answer(
        self,
        query: str,
        top_k: Optional[int] = None,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> RAGResponse:
        """Execute the end-to-end RAG pipeline for a given customer query.

        Steps:
            1. Validate query.
            2. Retrieve relevant FAQ documents.
            3. Apply optional similarity threshold filtering.
            4. Construct grounded prompt & system instructions.
            5. Generate response using active LLM provider.
            6. Determine response status and format structured RAGResponse.

        Args:
            query: User's question string.
            top_k: Optional override for number of documents to retrieve.
            system_instruction: Optional override for system instruction prompt.
            temperature: Optional generation temperature override.
            max_tokens: Optional maximum output tokens override.

        Returns:
            RAGResponse containing generated answer, source references, status, and metadata.

        Raises:
            RAGInvalidQueryError: If query is empty or whitespace-only.
            RAGRetrievalError: If retrieval engine encounters an operational failure.
            RAGPromptError: If prompt construction fails.
            RAGGenerationError: If LLM generation fails.
            RAGEmptyResponseError: If generated text is empty.
        """
        pipeline_start_time = time.perf_counter()

        # 1. Query validation
        if not isinstance(query, str):
            raise RAGInvalidQueryError(f"Query must be a string, got {type(query).__name__}")
        clean_query = query.strip()
        if not clean_query:
            raise RAGInvalidQueryError("Query cannot be empty or whitespace only")

        # 2. Retrieval step
        eff_top_k = top_k or self._top_k or self._settings.retrieval_top_k
        retrieval_metadata = {}
        retrieved_docs: List[RetrievedDocument] = []

        try:
            retrieval_result = self._retrieval_engine.retrieve(clean_query, top_k=eff_top_k)
            retrieved_docs = list(retrieval_result.documents)
            retrieval_metadata = {
                "collection_name": retrieval_result.collection_name,
                "requested_top_k": retrieval_result.requested_top_k,
                "retrieved_count": retrieval_result.retrieved_count,
                "embedding_provider": retrieval_result.embedding_provider,
                "embedding_model": retrieval_result.embedding_model,
                "embedding_dimensions": retrieval_result.embedding_dimensions,
                "retrieval_duration_seconds": retrieval_result.duration_seconds,
            }
        except RetrievalInvalidQueryError as e:
            raise RAGInvalidQueryError(str(e), original_error=e) from e
        except EmptyCollectionError as e:
            logger.warning("Retrieval collection is empty: %s", e)
            retrieved_docs = []
            retrieval_metadata = {"warning": "Empty knowledge base collection"}
        except RetrievalError as e:
            raise RAGRetrievalError(f"Retrieval operation failed: {e}", original_error=e) from e
        except Exception as e:
            raise RAGRetrievalError(f"Unexpected retrieval failure: {e}", original_error=e) from e

        # 3. Optional similarity threshold filtering (extensible, none by default)
        eff_threshold = self._similarity_threshold
        if eff_threshold is not None:
            filtered_docs = [doc for doc in retrieved_docs if doc.similarity >= eff_threshold]
            retrieval_metadata["applied_similarity_threshold"] = eff_threshold
            retrieval_metadata["filtered_count"] = len(filtered_docs)
        else:
            filtered_docs = retrieved_docs

        # 3b. Zero-document short-circuit:
        # If no documents are retrieved, or all documents are filtered out by the threshold,
        # return an insufficient_context response immediately without calling the LLM provider.
        if len(filtered_docs) == 0:
            total_duration = max(0.0, time.perf_counter() - pipeline_start_time)
            return RAGResponse(
                query=clean_query,
                answer=DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE,
                status=ResponseStatus.INSUFFICIENT_CONTEXT,
                sources=[],
                retrieval_metadata=retrieval_metadata,
                llm_provider=self._llm_provider.provider_name,
                llm_model=self._llm_provider.model_name,
                llm_tokens=None,
                generation_duration_seconds=0.0,
                total_duration_seconds=round(total_duration, 4),
            )

        # 4. Context and Prompt Construction
        try:
            context_str = build_context(filtered_docs)
            prompt_str = build_grounded_prompt(query=clean_query, context=context_str)
            active_sys_instruction = build_system_instruction(system_instruction)
        except Exception as e:
            raise RAGPromptError(f"Failed to construct grounded prompt: {e}", original_error=e) from e

        # 5. Extract Source References
        source_references: List[SourceReference] = []
        for doc in filtered_docs:
            faq_id = str(doc.metadata.get("faq_id") or doc.id)
            category = str(doc.metadata.get("category") or "umum")
            source_references.append(
                SourceReference(
                    document_id=faq_id,
                    category=category,
                    rank=doc.rank,
                    similarity=round(doc.similarity, 4) if doc.similarity is not None else None,
                    cosine_distance=round(doc.cosine_distance, 4) if doc.cosine_distance is not None else None,
                    metadata=dict(doc.metadata),
                )
            )

        # 6. LLM Generation
        try:
            llm_response = self._llm_provider.generate_response(
                prompt=prompt_str,
                system_instruction=active_sys_instruction,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except LLMUnavailableError as e:
            raise RAGUnavailableError(f"LLM service is temporarily unavailable: {e}", original_error=e) from e
        except LLMError as e:
            raise RAGGenerationError(f"LLM generation failed: {e}", original_error=e) from e
        except Exception as e:
            raise RAGGenerationError(f"Unexpected error during generation: {e}", original_error=e) from e

        raw_answer_text = llm_response.text.strip() if llm_response.text else ""
        if not raw_answer_text:
            raise RAGEmptyResponseError("LLM returned an empty answer")

        # 7. Parse response status protocol and strip internal markers from user answer
        status, clean_answer_text = parse_llm_response_with_protocol(
            raw_text=raw_answer_text,
            document_count=len(filtered_docs),
        )

        total_pipeline_duration = max(0.0, time.perf_counter() - pipeline_start_time)

        token_details = None
        if (
            llm_response.input_tokens is not None
            or llm_response.output_tokens is not None
            or llm_response.total_tokens is not None
        ):
            token_details = {
                "input_tokens": llm_response.input_tokens,
                "output_tokens": llm_response.output_tokens,
                "total_tokens": llm_response.total_tokens,
            }

        return RAGResponse(
            query=clean_query,
            answer=clean_answer_text,
            status=status,
            sources=source_references,
            retrieval_metadata=retrieval_metadata,
            llm_provider=llm_response.provider_name,
            llm_model=llm_response.model_name,
            llm_tokens=token_details,
            generation_duration_seconds=round(llm_response.duration_seconds, 4),
            total_duration_seconds=round(total_pipeline_duration, 4),
        )

