# Project Progress — DISURUHSURUH RAG Chatbot

This document records the historical development progress of the **DISURUHSURUH RAG Chatbot** by major version and captures the verified current state of the repository for future development sessions.

For project overview and CLI usage, see [README.md](../README.md). For forward-looking plans, see [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md).

---

## A. Project Context

- **Project Purpose**: Customer service Retrieval-Augmented Generation (RAG) chatbot for **DISURUHSURUH**, an Indonesian UMKM business in Samarinda, East Kalimantan, covering services such as *Antar Barang*, *Titip Beli*, *Bersih-Bersih*, and general service procedures.
- **Technical Approach**: Pure, modular Python (`>=3.10`) using Pydantic Settings, local persistent ChromaDB, interchangeable embedding providers, and interchangeable LLM providers. The project deliberately avoids heavyweight orchestration frameworks such as LangChain and LlamaIndex.
- **Architectural Principles**:
  - **Strict Grounding**: Answers must be grounded in retrieved FAQ documents; unverified policies, pricing, or hours must not be hallucinated.
  - **Explicit Indexing**: Knowledge-base indexing is an explicit operation and must never be triggered automatically during application startup.
  - **Interface Decoupling**: Core RAG orchestration and shared service initialization are decoupled from delivery interfaces (CLI today, FastAPI planned for V2).
- **Scope Boundaries**: The RAG chatbot handles FAQ-grounded informational Q&A and insufficient-context escalation only. Website UI, order management, and transactional business logic remain separate.

---

## B. V1 — CLI-Based RAG Foundation

**Status:** Completed

### Completed Subsystems

1. **Configuration & Path Resolution** ([settings.py](../src/disuruhsuruh_rag/config/settings.py), [pyproject.toml](../pyproject.toml), [requirements.txt](../requirements.txt)):
   - Centralized `Settings` (`pydantic-settings`) with `get_settings()` singleton.
   - `get_project_root()` / `PROJECT_ROOT` anchors `.env` loading and relative `chroma_persist_directory` / `knowledge_base_path` paths independently of the current working directory.

2. **Knowledge Base & Document Processing** ([knowledge_base/](../src/disuruhsuruh_rag/knowledge_base/), [document_processing/](../src/disuruhsuruh_rag/document_processing/)):
   - `FAQEntry` Pydantic schema, JSON loader, and collection integrity validators.
   - Transformation of FAQ entries into `ProcessedDocument` objects with preserved metadata (`faq_id`, `category`).

3. **Embedding Providers** ([embeddings/](../src/disuruhsuruh_rag/embeddings/)):
   - `BaseEmbeddingProvider` protocol, `AbstractEmbeddingProvider`, and `create_embedding_provider()` factory.
   - Adapters for Gemini (`gemini-embedding-001`), OpenAI (`text-embedding-3-small`), and local CPU `BAAI/bge-m3` ([bge_m3.py](../src/disuruhsuruh_rag/embeddings/providers/bge_m3.py), lazily loaded).

4. **Persistent Vector Store & Indexing** ([vector_store/](../src/disuruhsuruh_rag/vector_store/), [indexing/](../src/disuruhsuruh_rag/indexing/)):
   - `ChromaVectorStore` wrapping `chromadb.PersistentClient` with explicit embeddings (`embedding_function=None`), cosine distance metric validation, and deterministic collection naming (`generate_collection_name()`).
   - `index_knowledge_base()` supporting standard indexing and safe staged rebuilds (`force_reindex=True`) via temporary collections and rollback-protected promotion.

5. **Retrieval Engine** ([retrieval/engine.py](../src/disuruhsuruh_rag/retrieval/engine.py)):
   - `RetrievalEngine.retrieve()` validates queries and `top_k`, verifies collection existence and compatibility without creating empty collections, embeds the query, queries ChromaDB, and returns ranked `RetrievedDocument` results.

6. **LLM Providers** ([llm/](../src/disuruhsuruh_rag/llm/)):
   - `BaseLLMProvider` protocol, `AbstractLLMProvider`, `create_llm_provider()` factory, and adapters for Gemini (`google-genai`), Groq, and OpenAI.
   - Structured exception hierarchy ([llm/exceptions.py](../src/disuruhsuruh_rag/llm/exceptions.py)) with `sanitize_sensitive_text()` masking common API key prefixes (`sk-`, `AIza`, `gsk_`, `AQ.`).

7. **Grounded RAG Pipeline & Fallback Behavior** ([rag/pipeline.py](../src/disuruhsuruh_rag/rag/pipeline.py), [rag/models.py](../src/disuruhsuruh_rag/rag/models.py), [rag/prompt.py](../src/disuruhsuruh_rag/rag/prompt.py)):
   - `RAGPipeline.answer()` orchestrates query validation, retrieval, optional `similarity_threshold` filtering, zero-document short-circuiting (`DEFAULT_INSUFFICIENT_CONTEXT_MESSAGE`), grounded prompt construction, LLM generation, and `STATUS: [ANSWERED]` / `STATUS: [INSUFFICIENT_CONTEXT]` protocol parsing (stripping internal status markers from user-facing text).
   - Produces `RAGResponse` containing `query`, `answer`, `status`, `sources` (`SourceReference`), `retrieval_metadata`, `llm_provider`, `llm_model`, `llm_tokens`, and timing metrics.

8. **Shared Service Initialization** ([service/](../src/disuruhsuruh_rag/service/)):
   - Extracted `initialize_rag_pipeline()` and `verify_knowledge_base_indexed()` into `disuruhsuruh_rag.service`, plus `ServiceError` and `CollectionNotIndexedError`.
   - Verified decoupled from `disuruhsuruh_rag.cli` and safe against accidental auto-indexing.

9. **CLI Interface** ([cli/](../src/disuruhsuruh_rag/cli/)):
   - `cli/main.py` dispatches explicit `--index` / `--force-reindex` operations or initializes `RAGPipeline` via `disuruhsuruh_rag.service` for one-shot (`-q` / positional) and interactive (`CLIApp`) modes.
   - `cli/initialization.py` and `cli/exceptions.py` act as compatibility wrappers delegating to `disuruhsuruh_rag.service`.

10. **Evaluation Framework** ([evaluation/](../src/disuruhsuruh_rag/evaluation/)):
    - `RetrievalBenchmarkRunner` and `LLMRunner` / `AnswerEvaluator` for retrieval metrics (Precision@k, Recall@k, MRR@k, out-of-domain metrics, threshold analysis) and controlled multi-provider LLM comparison.

### Verified Git Milestones (V1)
- `966f4f7` (2026-11-29) — `chore: establish RAG project baseline`
- `76e403c` (2026-11-29) — `refactor: extract shared RAG service initialization`

---

## C. V2 — API Integration

**Status:** Planned / Design Stage (not yet implemented)

### Objective & Rationale
Expose the existing shared RAG service (`disuruhsuruh_rag.service`) over HTTP via FastAPI so web or external clients can consume the chatbot without duplicating RAG logic or modifying CLI workflows.

### Current Implementation Status
- `src/disuruhsuruh_rag/api/` **does not exist**.
- `fastapi` is **not** declared in [pyproject.toml](../pyproject.toml) or [requirements.txt](../requirements.txt) and is not installed in `.venv` (`uvicorn 0.54.0` is present in `.venv` as a transitive dependency).
- No HTTP endpoints, Bearer authentication, readiness state tracking, or API tests exist yet.

### Agreed Architecture & Design Decisions
- **Proposed Endpoints**:
  - `GET /health` — Liveness probe indicating the API process is alive.
  - `GET /ready` — Readiness probe indicating whether `RAGPipeline` initialization has completed successfully (must remain separate from liveness; initialization failure must not terminate the server).
  - `POST /chat` — Accepts `{"query": "..."}` only (provider/model remain backend-managed), delegates to the process-scoped `RAGPipeline`, and returns a **filtered public response** rather than the full internal `RAGResponse`.
- **Authentication**: Bearer token authentication isolated from CLI configuration and applied to `POST /chat` only (not `/health` or `/ready`).
- **Error Handling & Logging**: Public API errors must be sanitized (no raw `str(exc)`), provider authentication errors must not be mapped to client Bearer `401` errors, and raw user queries must not be logged by default.
- **Indexing Lifecycle**: API startup must use `initialize_rag_pipeline(check_collection=True)` and must never trigger automatic knowledge-base indexing.
- **Concurrency Scope**: Target 1 Uvicorn worker for MVP; perform targeted investigation and fixes (rather than adding unnecessary global locks) for shared-state risks such as unlocked lazy loading in `BGEM3EmbeddingProvider._ensure_model_loaded()` and thread-safety of `chromadb.PersistentClient` / SDK clients under concurrent requests.
- **Testing Expectations**: Automated tests covering `/health`, `/ready` lifecycle (pending/ready/failed), Bearer auth isolation, sanitized error responses, metadata filtering, non-auto-indexing startup, and concurrency behavior.

**Next Implementation Milestone:** Finalize API Contract v1 (schemas, query validation, error mapping, readiness lifecycle, timeout strategy) and complete targeted concurrency/readiness verification before implementing `src/disuruhsuruh_rag/api/`.

---

## D. V3 and V4 (Planned / Tentative Future Directions)

- **V3 — Integration and Deployment (Planned / Tentative)**: Integrate the V2 API with the DISURUHSURUH website or client applications (keeping business/transactional logic separate) and prepare deployment packaging and production operational configuration. No platform or integration mechanism is committed yet.
- **V4 — Improvement and Optimization (Planned / Tentative)**: Potential future work on retrieval threshold calibration, knowledge-base management workflows, observability, and performance/reliability tuning based on operational feedback.

---

## E. Current Project State

- **Current Major Version & Status**: **V1 (Completed)**; **V2 (Planned / Design Stage)**.
- **Latest Verified Code Checkpoint & Git State**:
  - **Latest verified code checkpoint**: `76e403cea5a83a04091a6f98891c1c58f1a0ddc8` (`76e403c` — `refactor: extract shared RAG service initialization`).
  - **Documentation creation commit**: `53ecd5f8e679fced867ec11e26a47551ee83d2bc` (`53ecd5f` — `docs: add project roadmap and progress tracking`). This commit updates documentation only and does not supersede the latest verified code checkpoint.
  - **Git synchronization after initial documentation push**: On branch `main`, local `HEAD` and `origin/main` were verified synchronized after the push of `53ecd5f`, with a clean working tree after that push.
- **Current Implemented Capabilities**:
  - End-to-end CLI-based RAG chatbot (`disuruhsuruh-rag` / `python -m disuruhsuruh_rag.cli`) with explicit `--index` / `--force-reindex`, one-shot, and interactive modes.
  - Shared, CLI-independent service initialization (`disuruhsuruh_rag.service`) and CWD-independent `Settings`.
  - Multi-provider embedding and LLM support with grounded `STATUS` protocol and insufficient-context fallback.
  - Offline retrieval and controlled LLM evaluation framework.
- **Latest Verified Test Results & Scope**:
  - Executed on 2026-12-02 via `.venv\Scripts\python.exe -m pytest tests/test_service.py tests/test_config.py tests/test_cli.py tests/test_rag.py -v`: **61 passed, 0 failed, 0 skipped** (in 4.43s) using mocked/local dependencies without external provider calls.
  - Other test modules in `tests/` (`test_retrieval.py`, `test_vector_store.py`, `test_indexing.py`, `test_knowledge_base.py`, `test_document_processing.py`, `test_embeddings.py`, `test_llm.py`, `test_evaluation.py`, `test_llm_evaluation.py`) were not executed in this verification run.
- **Known Limitations & Technical Debt**:
  - No FastAPI package (`src/disuruhsuruh_rag/api/`), HTTP endpoints, or API tests exist.
  - [README.md](../README.md) directory tree is slightly out of date relative to `76e403c` (omits `service/`, `evaluation/`, and `test_service.py`).
  - `BGEM3EmbeddingProvider._ensure_model_loaded()` lazily mutates `self._model` without a thread lock.
  - `RAGError` and `LLMError` mask known key prefixes via `sanitize_sensitive_text()` but still wrap underlying `str(e)` messages; strict HTTP error sanitization is required in V2.
  - `RAGResponse` exposes internal metadata (`retrieval_metadata`, `SourceReference.metadata`, `llm_provider`, `llm_model`, `llm_tokens`) that must be filtered before public API exposure.
- **Important Unresolved Questions**:
  - Exact field-level schema for the filtered public `POST /chat` response.
  - Thread-safety behavior of `chromadb.PersistentClient` and provider SDK clients under concurrent FastAPI requests in a single Uvicorn worker.
  - Empirical calibration of `retrieval_similarity_threshold` (currently `None` by default).
- **Immediate Next Development Milestone**: **Finalize API Contract v1 and complete targeted implementation-readiness verification before starting the FastAPI implementation.** This preparation should finalize or verify:
  - Public request and response schemas, including the exact filtered response fields (pending final schema decision).
  - Query validation rules and maximum length (pending final limit decision).
  - HTTP error mapping and sanitized public error messages (pending final error catalog/mapping).
  - Readiness behavior during initialization and after initialization failure.
  - Timeout and slow-provider handling strategy (pending timeout policy).
  - Targeted concurrency risks involving shared provider/model state and clients (e.g., `BGEM3EmbeddingProvider` lazy loading and `chromadb.PersistentClient` / SDK client thread-safety).

### Documentation Status
- [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md) and [PROJECT_PROGRESS.md](./PROJECT_PROGRESS.md) were created and reviewed.
- Both files were included in commit `53ecd5f` (`docs: add project roadmap and progress tracking`).
- Commit `53ecd5f` was successfully pushed to `origin/main`, and local and remote `main` branches were verified synchronized after the push.
- Purpose: `PROJECT_ROADMAP.md` defines forward-looking development direction; `PROJECT_PROGRESS.md` records historical progress and the verified current technical state.
