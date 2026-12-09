# Project Progress — DISURUHSURUH RAG Chatbot

This document records the historical development progress of the **DISURUHSURUH RAG Chatbot** by major version and captures the verified current state of the repository for future development sessions.

For project overview and CLI usage, see [README.md](../README.md). For forward-looking plans, see [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md). For the latest deployment record, see [DEPLOYMENT_CHECKPOINT.md](./DEPLOYMENT_CHECKPOINT.md).

---

## A. Project Context

- **Project Purpose**: Customer service Retrieval-Augmented Generation (RAG) chatbot for **DISURUHSURUH**, an Indonesian UMKM business in Samarinda, East Kalimantan, covering services such as *Antar Barang*, *Titip Beli*, *Bersih-Bersih*, and general service procedures.
- **Technical Approach**: Pure, modular Python (`>=3.10`) using Pydantic Settings, interchangeable vector stores (local persistent ChromaDB and remote Qdrant Cloud), interchangeable embedding providers, and interchangeable LLM providers. The project deliberately avoids heavyweight orchestration frameworks such as LangChain and LlamaIndex.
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

## D. V3 and V4 (In Progress / Planned)

- **V3 — Integration and Deployment (In Progress — API Deployed & Handed Over; Website Integration Pending)**:
  - **Vector Store Abstraction & Qdrant Integration (`09c8af4`, 2026-12-07 — `feat: add Qdrant vector store integration`)**:
    - Added backend-independent `BaseVectorStore` protocol ([vector_store/base.py](../src/disuruhsuruh_rag/vector_store/base.py)), `VectorSearchMatch` / `VectorStoreConfigurationError` ([vector_store/models.py](../src/disuruhsuruh_rag/vector_store/models.py)), and `create_vector_store()` factory ([vector_store/factory.py](../src/disuruhsuruh_rag/vector_store/factory.py)).
    - Refactored `ChromaVectorStore` ([vector_store/chroma.py](../src/disuruhsuruh_rag/vector_store/chroma.py)) and implemented `QdrantVectorStore` ([vector_store/qdrant.py](../src/disuruhsuruh_rag/vector_store/qdrant.py)) using `qdrant-client>=1.12.0`, cosine distance, payload preservation, and alias-based `force_reindex` promotion.
    - Extended `Settings` ([config/settings.py](../src/disuruhsuruh_rag/config/settings.py)) with `VECTOR_STORE_PROVIDER` (default `chroma`), `QDRANT_URL`, and `QDRANT_API_KEY`, and wired `service`, `retrieval`, `indexing`, and `evaluation` to `BaseVectorStore`.
  - **Qdrant Cloud Live Connection, Indexing & Retrieval Verification (2026-12-07)**:
    - Verified live Qdrant Cloud Free cluster connectivity (`get_collections()`), indexed the `9` experimental FAQ entries via `python -m disuruhsuruh_rag.cli --index`, verified remote metadata (`3072` dims, `cosine`, `9` points), and verified live domain retrieval and out-of-domain `insufficient_context` responses.
  - **Render Configuration Alignment (`b16fa04`, 2026-12-07 — `chore: align Render configuration with Qdrant`)**:
    - Updated [render.yaml](../render.yaml) (building on `2e128c5`) to `VECTOR_STORE_PROVIDER=qdrant`, `buildCommand: pip install .`, `/ready` health check, `1` Uvicorn worker, and `sync: false` secrets (`QDRANT_URL`, `QDRANT_API_KEY`, `API_BEARER_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`), with matching documentation in [README.md](../README.md).
  - **Milestone 4 — Public Render Deployment & Website Handover (`2026-12-09`)**:
    - Deployed `disuruhsuruh-rag-api` (`disuruhsuruh-rag-blueprint`) on Render Free at `https://disuruhsuruh-rag-api.onrender.com` with Qdrant Cloud, Gemini embeddings, and Groq LLM.
    - Manually verified `GET /health` (`200`), `GET /ready` (`200`), `POST /chat` (`200` `answered` for domain query, `200` `insufficient_context` for `"Siapa presiden pertama Indonesia?"`, `401` for missing/invalid tokens), raw UTF-8 byte encoding, and public Swagger/OpenAPI endpoints (`/docs`, `/openapi.json`).
    - Completed Website API Integration Handover (Base URL, contract, examples, Node.js integration snippet, Swagger/OpenAPI URLs, and private-channel Bearer token). Website integration (`PENDING / IN PROGRESS`) and end-to-end acceptance testing (`NOT STARTED`) remain.
- **V4 — Improvement and Optimization (Planned / Tentative)**: Potential future work on retrieval threshold calibration, knowledge-base management workflows, observability, and performance/reliability tuning based on operational feedback.

---

## E. Current Project State

- **Current Major Version & Status**: **V1 (Completed)**; **V2 (Completed)**; **V3 (In Progress — API Deployed & Handed Over on `2026-12-09`; Website Integration Pending)**.
- **Deployment Checkpoint Date:** `2026-12-09` (see [DEPLOYMENT_CHECKPOINT.md](./DEPLOYMENT_CHECKPOINT.md)).
- **Latest Verified Code Checkpoint & Git State**:
  - **Latest verified code checkpoint**: `b16fa04dc0891e51361b35269a610c56bc4da220` (`b16fa04` — `chore: align Render configuration with Qdrant`), building on `09c8af4` (`feat: add Qdrant vector store integration`), `2e128c5` (`feat: add Render deployment configuration`), `00883bf` (`chore: finalize packaging and clean environment verification`), `836c72f` (`feat: add FastAPI v1 interface`), and `76e403c` (`refactor: extract shared RAG service initialization`).
- **Current Architecture**:
  - The FastAPI RAG service (`https://disuruhsuruh-rag-api.onrender.com`) is deployed independently from the Node.js/Express website backend; `API_BEARER_TOKEN` stays server-side; API startup validates the existing Qdrant collection (`check_collection=True`) without auto-indexing, separate from offline CLI indexing (`--index`).
  - Vector store and providers remain configurable (`chroma` or `qdrant`; Gemini, OpenAI, or BGE-M3 embeddings; Groq, Gemini, or OpenAI LLMs); the vector store only stores/retrieves vectors and never calls the embedding or LLM providers:

```mermaid
sequenceDiagram
    autonumber
    participant Client as Website Frontend & Node.js Backend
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
    Pipe->>VS: Validate collection & retrieve top-k vectors
    VS-->>Pipe: Ranked matches
    Pipe->>Pipe: Filter matches (short-circuit if 0 docs), build context & grounded prompt
    Pipe->>LLM: Generate grounded answer with system instruction
    LLM-->>Pipe: Raw response with STATUS marker
    Pipe-->>API: Determine status & return RAGResponse
    API-->>Client: Project ChatResponse (query, answer, status, sources)
```
- **Current Implemented Capabilities**:
  - End-to-end CLI-based RAG chatbot (`disuruhsuruh-rag` / `python -m disuruhsuruh_rag.cli`) with explicit `--index` / `--force-reindex`, one-shot, and interactive modes.
  - Standalone FastAPI v1 REST API (`disuruhsuruh_rag.api.main:app`) deployed on Render Free (`https://disuruhsuruh-rag-api.onrender.com`) with `/health`, `/ready`, `/chat`, `/docs`, `/openapi.json`, isolated `API_BEARER_TOKEN` auth, sanitized error mapping, filtered public responses, `LOG_LEVEL`-configured logging, and single-process lifespan initialization without auto-indexing.
  - Interchangeable vector store backends (`chroma` local persistent default; `qdrant` remote Qdrant Cloud) via `BaseVectorStore` and `create_vector_store()`.
  - Shared, CLI-independent service initialization (`disuruhsuruh_rag.service`) and CWD-independent `Settings`.
  - Multi-provider embedding and LLM support (including thread-safe BGE-M3 lazy initialization) with grounded `STATUS` protocol and insufficient-context fallback.
  - Offline retrieval and controlled LLM evaluation framework.
- **Latest Verified Automated Test Results & Scope (`2026-12-09`)**:
  - Full pytest suite (`.venv\Scripts\python.exe -m pytest -q`): **264 passed, 2 skipped, 0 failed** in `18.56s` (2 skipped are optional live Gemini embedding/LLM tests).
  - Bytecode/syntax check (`.venv\Scripts\python.exe -m compileall -q src tests`): exited with code `0`.
- **Latest Manual Public Deployment Verification (`2026-12-09`)**:
  - Public endpoints verified on `https://disuruhsuruh-rag-api.onrender.com`: `GET /health` (`200`), `GET /ready` (`200`), `POST /chat` with valid token (`200` `answered`), `POST /chat` with OOD query (`200` `insufficient_context`), `POST /chat` missing/invalid token (`401`), `/docs`, and `/openapi.json`. Raw UTF-8 response bytes verified valid.
- **Known Limitations & Technical Debt**:
  - `data/knowledge_base/faq.json` and the live Qdrant collection contain **9 experimental/temporary FAQs** not yet approved by the business owner; unverified/disputed items include operating hours, *Antar Barang* pricing examples, *Titip Beli* additional fees, *Bersih-Bersih* pricing, and cancellation fee/policy.
  - Render Free may spin down after inactivity (cold start potentially 50s+); Qdrant Cloud Free has inactivity/resource limits. The service is for academic prototype/demo scope and has not undergone load/stress testing or production-readiness certification.
  - [README.md](../README.md) directory tree (Section 2) omits newer `service/`, `evaluation/`, and `api/` packages.
  - Thread-safety of `chromadb.PersistentClient`, `QdrantClient`, and third-party SDK clients under high concurrent load has not been stress-tested.
- **Website Integration Status**:
  - **API deployment:** COMPLETED (`https://disuruhsuruh-rag-api.onrender.com`)
  - **API handover:** COMPLETED (Base URL, endpoint contract, request/response examples, Node.js example, Swagger/OpenAPI URLs, and private-channel Bearer token shared)
  - **Website integration:** PENDING / IN PROGRESS
  - **Website end-to-end acceptance testing:** NOT STARTED
- **Immediate Next Development Milestone**: Complete Website Backend (Node.js/Express) integration and run end-to-end website acceptance testing, followed by business-owner FAQ approval/re-indexing and empirical `retrieval_similarity_threshold` calibration.

### Documentation Status
- [PROJECT_ROADMAP.md](./PROJECT_ROADMAP.md), [PROJECT_PROGRESS.md](./PROJECT_PROGRESS.md), and [DEPLOYMENT_CHECKPOINT.md](./DEPLOYMENT_CHECKPOINT.md) reflect the Milestone 4 deployment checkpoint as of `2026-12-09`.
