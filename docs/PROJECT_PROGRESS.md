# Project Progress — DISURUHSURUH RAG Chatbot

This document records the historical development progress of the **DISURUHSURUH RAG Chatbot** by major version and captures the verified current state of the repository for future development sessions.

For project overview and usage, see [README.md](../README.md). For forward-looking plans, see [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md). For the final acceptance and handover record, see [FINAL_ACCEPTANCE_AND_HANDOVER.md](./FINAL_ACCEPTANCE_AND_HANDOVER.md) (and [DEPLOYMENT_CHECKPOINT.md](./DEPLOYMENT_CHECKPOINT.md) for the earlier 2026-12-09 baseline).

---

## A. Project Context

- **Project Purpose**: Customer service Retrieval-Augmented Generation (RAG) chatbot for **DISURUHSURUH**, an Indonesian UMKM business in Samarinda, East Kalimantan, covering services such as *Antar Barang*, *Titip Beli*, *Pickup*, *Cleaning*, *Cuci Tandon*, and website usage procedures.
- **Technical Approach**: Pure, modular Python (`>=3.10`) using Pydantic Settings, interchangeable vector stores (local persistent ChromaDB and remote Qdrant Cloud), interchangeable embedding providers, and interchangeable LLM providers. The project deliberately avoids heavyweight orchestration frameworks such as LangChain and LlamaIndex.
- **Architectural Principles**:
  - **Strict Grounding**: Answers must be grounded in retrieved knowledge documents; unverified policies, pricing, or hours must not be hallucinated.
  - **Explicit Indexing**: Knowledge-base indexing is an explicit operation and must never be triggered automatically during application startup.
  - **Interface Decoupling**: Core RAG orchestration and shared service initialization remain decoupled from delivery interfaces (both the FastAPI REST API and the CLI are implemented as separate delivery interfaces).
- **Scope Boundaries**: The RAG chatbot handles grounded informational Q&A and insufficient-context escalation only. Website UI, order management, and transactional business logic remain separate.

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

## D. V3 and V4 (Completed / Planned)

- **V3 — Integration and Deployment (Completed — Backend API & Official KB Deployed; External Website Testing Managed Separately)**:
  - **Vector Store Abstraction & Qdrant Integration (`09c8af4`, 2026-12-07 — `feat: add Qdrant vector store integration`)**:
    - Added backend-independent `BaseVectorStore` protocol ([vector_store/base.py](../src/disuruhsuruh_rag/vector_store/base.py)), `VectorSearchMatch` / `VectorStoreConfigurationError` ([vector_store/models.py](../src/disuruhsuruh_rag/vector_store/models.py)), and `create_vector_store()` factory ([vector_store/factory.py](../src/disuruhsuruh_rag/vector_store/factory.py)).
    - Refactored `ChromaVectorStore` ([vector_store/chroma.py](../src/disuruhsuruh_rag/vector_store/chroma.py)) and implemented `QdrantVectorStore` ([vector_store/qdrant.py](../src/disuruhsuruh_rag/vector_store/qdrant.py)) using `qdrant-client>=1.12.0`, cosine distance, payload preservation, and alias-based `force_reindex` promotion.
    - Extended `Settings` ([config/settings.py](../src/disuruhsuruh_rag/config/settings.py)) with `VECTOR_STORE_PROVIDER` (default `chroma`), `QDRANT_URL`, and `QDRANT_API_KEY`, and wired `service`, `retrieval`, `indexing`, and `evaluation` to `BaseVectorStore`.
  - **Initial Qdrant Cloud & Render Free Deployment (`b16fa04`, 2026-12-07 to 2026-12-09)**:
    - Verified live Qdrant Cloud Free cluster connectivity (`9` experimental FAQ entries) and deployed `disuruhsuruh-rag-api` on Render Free at `https://disuruhsuruh-rag-api.onrender.com` (see historical snapshot [DEPLOYMENT_CHECKPOINT.md](./DEPLOYMENT_CHECKPOINT.md)).
  - **Structured Knowledge Base & Multi-Source Indexing (`26ad838`, `975a6f5`, `2e158e6`, `929d725`, 2026-12-09 to 2026-12-10)**:
    - Implemented `KnowledgeDocument` schema/processor, dedicated loader, and multi-source indexing (`--kb-format document` with multiple `--kb-path` flags).
    - Added approved official datasets: `data/knowledge_base/business_kb.json` (`14` documents, `BIZ-001`–`BIZ-014`) and `data/knowledge_base/website_kb.json` (`15` documents, `WEB-001`–`WEB-015`), separated via `domain` metadata (`business_services` vs. `website_usage`).
  - **Qdrant Alias Lifecycle & 29-Document Migration (`854f9ed`, 2026-12-10)**:
    - Implemented `QDRANT_COLLECTION_ALIAS` (default `disuruhsuruh_active`), versioned physical collections, atomic alias switching (`DeleteAliasOperation` + `CreateAliasOperation`), promotion reconciliation, and cleanup guards.
    - Migrated all `29` official documents into a versioned physical collection promoted behind `disuruhsuruh_active` while preserving the legacy `9`-entry physical collection for rollback.
  - **Answer Quality & Public Citation Sanitization (`1329a5c`, `ca36a3e`, 2026-12-10)**:
    - Raised default `llm_max_tokens` from `512` to `1536`, replaced legacy `[FAQ001]` prompt guidance with exact `BIZ-*`/`WEB-*` ID instructions and reference-vs-final pricing disclaimers (`1329a5c`); verified `16 PASS, 1 PARTIAL, 0 FAIL` (0 truncations, 0 citation errors) in Phase 3C/3D.
    - Added `_strip_public_citations()` in `ChatResponse.from_rag_response()` (`ca36a3e`) to hide internal document IDs from public `/chat` responses while preserving `PublicSource` metadata and internal `RAGResponse` traceability; verified live on Render in Phase 4E.
  - **Final Acceptance & Handover (`da9d32d`, 2026-12-10)**:
    - Added [FINAL_ACCEPTANCE_AND_HANDOVER.md](./FINAL_ACCEPTANCE_AND_HANDOVER.md) consolidating final architecture, contracts, test/evaluation evidence, operational procedures, and limitations.
- **V4 — Improvement and Optimization (Planned / Tentative)**: Potential future work on retrieval threshold calibration, knowledge-base management workflows, observability, and performance/reliability tuning based on operational feedback.

---

## E. Current Project State

- **Current Major Version & Status**: **V1 (Completed)**; **V2 (Completed)**; **V3 (Completed — Backend API, 29-Doc Official KB, & Handover Completed; External Website UI Acceptance Managed Separately)**.
- **Final Acceptance Record:** [FINAL_ACCEPTANCE_AND_HANDOVER.md](./FINAL_ACCEPTANCE_AND_HANDOVER.md) (`da9d32d`, `2026-12-10`).
- **Latest Application Code Checkpoint**: `ca36a3e39c93f18747afd7f6459944e93fff2dba` (`ca36a3e` — `fix(api): hide internal citations from public responses`).
- **Deployed Production Architecture**:
  - The FastAPI RAG service (`https://disuruhsuruh-rag-api.onrender.com`) runs independently on Render Free (`uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port $PORT --workers 1`, Python `3.13.5`) with Gemini `gemini-embedding-001` (`3072` dims), Qdrant Cloud alias `disuruhsuruh_active` (`29` official documents), and Groq `openai/gpt-oss-120b` (`llm_max_tokens=1536`, `llm_temperature=0.0`).
  - API startup validates the active Qdrant alias (`check_collection=True`) without auto-indexing; offline indexing uses `python -m disuruhsuruh_rag.cli --force-reindex --kb-format document --kb-path ...`.

```mermaid
sequenceDiagram
    autonumber
    participant Client as Website Backend (Server-Side)
    participant API as FastAPI /chat
    participant Pipe as RAGPipeline & RetrievalEngine
    participant Emb as Embedding Provider (deployed: Gemini)
    participant VS as Vector Store (deployed: Qdrant Cloud)
    participant LLM as LLM Provider (deployed: Groq)

    Client->>API: POST /chat (HTTPS + Server-Side Bearer Token)
    API->>API: Verify Bearer token & validate ChatRequest (1-1,000 trimmed chars)
    API->>Pipe: Execute RAGPipeline.answer(query)
    Pipe->>Pipe: Validate & strip query
    Pipe->>Emb: Generate query embedding
    Emb-->>Pipe: Query vector
    Pipe->>VS: Resolve alias & retrieve top-k vectors
    VS-->>Pipe: Ranked matches
    Pipe->>Pipe: Filter matches (short-circuit if 0 docs), build context & grounded prompt
    Pipe->>LLM: Generate grounded answer with system instruction
    LLM-->>Pipe: Raw response with STATUS marker
    Pipe-->>API: Determine status & return RAGResponse
    API-->>Client: Project ChatResponse (strip internal citations & return PublicSource list)
```
- **Current Implemented Capabilities**:
  - Standalone FastAPI v1 REST API (`disuruhsuruh_rag.api.main:app`) deployed on Render Free (`https://disuruhsuruh-rag-api.onrender.com`) with `/health`, `/ready`, `/chat`, `/docs`, `/openapi.json`, isolated `API_BEARER_TOKEN` auth, sanitized error mapping, public citation stripping, `PublicSource` projection, `LOG_LEVEL`-configured logging, and single-process lifespan initialization without auto-indexing.
  - CLI (`disuruhsuruh-rag` / `python -m disuruhsuruh_rag.cli`) supporting single-source FAQ and multi-source `KnowledgeDocument` indexing (`--force-reindex`), one-shot, and interactive modes.
  - Interchangeable vector store backends (`chroma` local default; `qdrant` remote Cloud with atomic logical-alias promotion) via `BaseVectorStore` and `create_vector_store()`.
  - Shared service initialization (`disuruhsuruh_rag.service`) and CWD-independent `Settings`.
  - Multi-provider embedding and LLM support (including thread-safe BGE-M3 lazy initialization) with grounded `STATUS` protocol and insufficient-context fallback.
  - Offline retrieval and controlled LLM evaluation framework.
- **Latest Verified Automated Test Results & Scope**:
  - Full pytest suite (`.\.venv\Scripts\pytest.exe`): **364 passed, 2 skipped, 0 failed** in `22.29s` (2 skipped are optional live Gemini embedding/LLM tests).
  - API suite (`tests/test_api.py`): **37 passed** (using FastAPI `TestClient` with mocked pipeline/providers).
  - Bytecode/syntax check (`python -m compileall -q src tests`): exited with code `0`.
- **Latest Live Pipeline & Production Verification**:
  - Phase 3C / 3D controlled 17-question evaluation against `disuruhsuruh_active`: **16 PASS, 1 PARTIAL** (Q13 omitted pre-order Cleaning video instruction), **0 FAIL**, 0 truncations, 0 citation errors.
  - Phase 4E production smoke tests on `https://disuruhsuruh-rag-api.onrender.com` (commit `ca36a3e`): `/health` (`200`), `/ready` (`200`), `POST /chat` Business/Website/Out-of-domain queries (`200`, `leaked_citations=[]`, `sources` intact) — **DEPLOYMENT AND SMOKE TEST PASSED**.
- **Known Limitations**:
  - Render Free spins down after inactivity (cold starts of 50s+); Qdrant Cloud Free and Groq `on_demand` tier (`8000` TPM on `openai/gpt-oss-120b`) have rate/resource limits.
  - `/chat` v1 is single-turn stateless (`{"query": "..."}`, `extra="forbid"`).
  - Website frontend UI, Aidis widget, and external website acceptance testing reside in the external website repository and remain unverified inside this repository.
  - Load/stress testing has not been performed; business accuracy depends on approved KB files (`business_kb.json`, `website_kb.json`) and admin confirmation (`082253332220`).
- **Website Integration Status**:
  - **Backend RAG API & Official KB Deployment:** COMPLETED (`https://disuruhsuruh-rag-api.onrender.com`)
  - **Team Handover Documentation:** COMPLETED ([FINAL_ACCEPTANCE_AND_HANDOVER.md](./FINAL_ACCEPTANCE_AND_HANDOVER.md))
  - **External Website Frontend/Widget Acceptance:** Managed externally in website repository (unverified in this repository)

### Documentation Status
- [FINAL_ACCEPTANCE_AND_HANDOVER.md](./FINAL_ACCEPTANCE_AND_HANDOVER.md), [README.md](../README.md), [PROJECT_PROGRESS.md](./PROJECT_PROGRESS.md), and [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md) reflect the final public release state; [DEPLOYMENT_CHECKPOINT.md](./DEPLOYMENT_CHECKPOINT.md) is preserved as the `2026-12-09` historical deployment baseline.
