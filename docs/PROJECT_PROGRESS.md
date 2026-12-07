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
  - **Interface Decoupling**: Core RAG orchestration and shared service initialization remain decoupled from delivery interfaces (both the CLI and the FastAPI REST API are implemented as separate delivery interfaces).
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

**Status:** Completed (FastAPI v1, Milestone 1, and Milestone 2 Approved)

### Objective & Rationale
Expose the existing shared RAG service (`disuruhsuruh_rag.service`) over HTTP via FastAPI so web or external clients can consume the chatbot without duplicating RAG logic or modifying CLI workflows.

### Implemented V2 Components & Milestones

1. **FastAPI v1 Interface (`836c72f`, 2026-12-02 — `feat: add FastAPI v1 interface`)** ([api/](../src/disuruhsuruh_rag/api/), [tests/test_api.py](../tests/test_api.py)):
   - Implemented `src/disuruhsuruh_rag/api/` (`main.py`, `lifespan.py`, `dependencies.py`, `auth.py`, `models.py`, `exceptions.py`, `routers/health.py`, `routers/chat.py`).
   - `GET /health` (liveness `200`), `GET /ready` (`200` when `READY`, `503` when `STARTING`/`FAILED`), and synchronous `POST /chat` (`{"query": "..."}` trimmed, 1–1,000 chars, extra fields rejected with `422`).
   - Isolated `API_BEARER_TOKEN` authentication (`secrets.compare_digest()`, fail-closed `401` with `WWW-Authenticate: Bearer`), filtered public `ChatResponse` (`query`, `answer`, `status`, `sources` with `category`, `rank`, `similarity` only), and sanitized error mapping (`422`/`401`/`503`/`502`/`500`).
   - Added thread-safe double-checked locking to `BGEM3EmbeddingProvider._ensure_model_loaded()` ([bge_m3.py](../src/disuruhsuruh_rag/embeddings/providers/bge_m3.py)) with concurrency and failure-recovery tests ([tests/test_embeddings.py](../tests/test_embeddings.py)).

2. **Milestone 1 — Packaging & Configuration Hygiene (Completed & Approved)**:
   - Added `chromadb>=0.5.0` to runtime `dependencies` in [pyproject.toml](../pyproject.toml) and aligned `google-genai>=3.0.0` in [requirements.txt](../requirements.txt).
   - Documented `API_BEARER_TOKEN` in [.env.example](../.env.example), clearly distinguished from provider API keys.
   - Implemented `configure_api_logging()` in [api/lifespan.py](../src/disuruhsuruh_rag/api/lifespan.py) reading `Settings.log_level` without duplicate handlers and preserving root/`caplog` propagation, backed by regression tests in [tests/test_api.py](../tests/test_api.py).
   - Updated [README.md](../README.md) (Section 11) with standalone REST API prerequisites, configuration, explicit indexing, single-worker Uvicorn startup, and HTTP verification examples.
   - Verified full pytest suite: **253 passed, 2 skipped, 0 failed**.

3. **Milestone 2 — Clean Environment Verification (Completed & Approved)**:
   - Created a fresh external virtual environment using Python `3.13.5` and installed the package non-editably via `python -m pip install .`; verified `disuruhsuruh_rag` imported from `site-packages`.
   - Verified active configured providers: Gemini embedding (`gemini-embedding-001`) and Groq LLM (`openai/gpt-oss-120b`), with real Gemini embedding and Groq completion requests succeeding.
   - Verified existing ChromaDB collection read-only (`9` documents, expected Gemini embedding metadata).
   - Passed live Uvicorn HTTP smoke tests: `GET /health` (`200`), `GET /ready` (`200`), `POST /chat` authentication (`401` missing/invalid, `200` valid), answerable query (`answered`), and out-of-domain query (`insufficient_context` fallback).
   - Removed the temporary virtual environment and preserved `.env`, `.venv`, ChromaDB, and `data/knowledge_base/faq.json`.

---

## D. V3 and V4 (Planned / Tentative Future Directions)

- **V3 — Integration and Deployment (In Progress — Vector Store Abstraction & Remote DB Preparation)**:
  - **Deployment Direction Update**: Vercel is being evaluated as the target API hosting platform with **Qdrant Cloud Free** as the proposed remote vector database (replacing local-only ChromaDB for serverless hosting while keeping ChromaDB supported for local development).
  - **Vector Store Milestone 1 — Vector Store Abstraction & Qdrant Integration (Implemented, Uncommitted)**:
    - Added backend-independent `BaseVectorStore` protocol ([vector_store/base.py](../src/disuruhsuruh_rag/vector_store/base.py)), `VectorSearchMatch` / `VectorStoreConfigurationError` ([vector_store/models.py](../src/disuruhsuruh_rag/vector_store/models.py)), and `create_vector_store()` factory ([vector_store/factory.py](../src/disuruhsuruh_rag/vector_store/factory.py)).
    - Refactored `ChromaVectorStore` ([vector_store/chroma.py](../src/disuruhsuruh_rag/vector_store/chroma.py)) and implemented `QdrantVectorStore` ([vector_store/qdrant.py](../src/disuruhsuruh_rag/vector_store/qdrant.py)) using `qdrant-client>=1.12.0`, cosine distance, payload preservation, and alias-based `force_reindex` promotion.
    - Extended `Settings` ([config/settings.py](../src/disuruhsuruh_rag/config/settings.py)) with `VECTOR_STORE_PROVIDER` (default `chroma`), `QDRANT_URL`, and `QDRANT_API_KEY`, and wired `service`, `retrieval`, `indexing`, and `evaluation` to `BaseVectorStore`.
    - Verified via mocked Qdrant & full regression suite (**264 passed, 2 skipped, 0 failed**); real Qdrant Cloud connectivity has not yet been tested.
  - **Vector Store / Hosting Milestone 2 (Not Yet Started)**: Real Qdrant Cloud indexing verification and Vercel deployment configuration/validation.
  - **Previous Render Free Preparation (`2e128c5`)**: Added `.python-version`, `render.yaml`, and README Section 12 for Render Free demo/testing (not deployed).
- **V4 — Improvement and Optimization (Planned / Tentative)**: Potential future work on retrieval threshold calibration, knowledge-base management workflows, observability, and performance/reliability tuning based on operational feedback.

---

## E. Current Project State

- **Current Major Version & Status**: **V1 (Completed)**; **V2 (Completed — FastAPI v1, Milestone 1, and Milestone 2 Approved)**; **V3 (In Progress — Milestone 3.1 Configuration Prepared; Milestones 3.2 & 3.3 Not Started)**.
- **Latest Verified Code Checkpoint & Git State**:
  - **Latest verified code checkpoint**: `00883bf0a327c2fcdd9fc7d86a9ed6d34c7cec04` (`00883bf` — `chore: finalize packaging and clean environment verification`), building on the historical FastAPI v1 implementation checkpoint `836c72f` (`feat: add FastAPI v1 interface`) and V1 checkpoint `76e403c` (`refactor: extract shared RAG service initialization`).
  - **Historical documentation commits**: `53ecd5f` (`docs: add project roadmap and progress tracking`), `fdad5cb` (`docs: correct project progress git status`), and `c08daf4` (`docs: clarify historical git state labels`).
- **Current Implemented Capabilities**:
  - End-to-end CLI-based RAG chatbot (`disuruhsuruh-rag` / `python -m disuruhsuruh_rag.cli`) with explicit `--index` / `--force-reindex`, one-shot, and interactive modes.
  - Standalone FastAPI v1 REST API (`disuruhsuruh_rag.api.main:app`) with `/health`, `/ready`, and Bearer-protected `/chat`, sanitized error mapping, filtered public responses, `LOG_LEVEL`-configured logging, and single-process lifespan initialization without auto-indexing.
  - Shared, CLI-independent service initialization (`disuruhsuruh_rag.service`) and CWD-independent `Settings`.
  - Multi-provider embedding and LLM support (including thread-safe BGE-M3 lazy initialization) with grounded `STATUS` protocol and insufficient-context fallback.
  - Offline retrieval and controlled LLM evaluation framework.
- **Latest Verified Test Results & Scope**:
  - Full pytest suite: **264 passed, 2 skipped, 0 failed** (including mocked Qdrant adapter/factory tests; the 2 skipped tests are optional live Gemini embedding/LLM integration tests).
  - Clean-environment verification: non-editable `pip install .` into a fresh Python `3.13.5` venv succeeded, and live Uvicorn HTTP smoke tests passed against Gemini embeddings, Groq LLM, and the existing 9-document ChromaDB collection.
- **Known Limitations & Technical Debt**:
  - `data/knowledge_base/faq.json` currently contains 9 experimental FAQs not yet approved by the UMKM owner.
  - [README.md](../README.md) directory tree (Section 2) omits newer `service/`, `evaluation/`, and `api/` packages.
  - Thread-safety of `chromadb.PersistentClient` and third-party SDK clients under high concurrent load has not been stress-tested.
- **Important Unresolved Questions**:
  - Real Qdrant Cloud connectivity and remote indexing verification, plus Vercel deployment suitability (Milestone 2).
  - Empirical calibration of `retrieval_similarity_threshold` (currently `None` by default).
- **Immediate Next Development Milestone**: **Milestone 2 — Remote Qdrant Verification & Vercel Deployment Evaluation** (verify live Qdrant Cloud indexing/retrieval and evaluate Vercel Functions deployment).

### Documentation Status
- [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md) and [PROJECT_PROGRESS.md](./PROJECT_PROGRESS.md) track the project's major-version roadmap and verified development state.
- `PROJECT_PROGRESS.md` reflects Milestone 3.1 deployment configuration preparation; V3 deployment remains incomplete pending Milestones 3.2 and 3.3.
