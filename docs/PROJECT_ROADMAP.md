# Project Roadmap — DISURUHSURUH RAG Chatbot

This document outlines the forward-looking development direction for the **DISURUHSURUH RAG Chatbot** at a major-version level. It complements [README.md](../README.md) (overview and basic usage) and [PROJECT_PROGRESS.md](./PROJECT_PROGRESS.md) (historical progress and current state).

This roadmap is a living plan and may evolve as technical findings, business needs, and verification results emerge.

---

## Version Overview

| Version | Title | Status |
|---|---|---|
| **V1** | CLI-Based RAG Foundation | **Completed** |
| **V2** | API Integration | **Completed** |
| **V3** | Integration and Deployment | **In Progress** |
| **V4** | Improvement and Optimization | **Planned / Tentative** |

---

## Version Completion Criteria

A major version is marked **Completed** only when its defined goals and essential milestones are both implemented and verified—not merely because proposed tasks have been attempted:

- **Implementation & Verification**: Essential capabilities for the version must be present in the codebase and verified against agreed requirements.
- **Testing & Validation Evidence**: Relevant automated tests and validation checks must pass and be recorded as evidence.
- **Non-Binding Candidate Scope**: Items listed under planned or tentative candidate scope (such as V3 and V4 ideas) do not automatically become mandatory requirements for version completion.
- **Roadmap Evolution**: This roadmap may be revised whenever technical findings, verification results, or business needs justify adjustments.

---

## V1 — CLI-Based RAG Foundation

**Status:** Completed

### Goal
Establish a modular, pure-Python RAG chatbot (without LangChain or LlamaIndex) capable of answering DISURUHSURUH customer service inquiries strictly from a validated FAQ knowledge base, with explicit indexing and a CLI interface.

### Scope & Outcome
- CWD-independent configuration via Pydantic Settings.
- FAQ knowledge base validation, document processing, and explicit indexing into persistent ChromaDB.
- Interchangeable embedding providers (Gemini, OpenAI, BGE-M3) and LLM providers (Gemini, Groq, OpenAI).
- Grounded RAG pipeline with `STATUS: [ANSWERED]` / `STATUS: [INSUFFICIENT_CONTEXT]` protocol and fallback behavior.
- Shared application service layer (`disuruhsuruh_rag.service`) decoupled from the CLI.
- Interactive and one-shot CLI workflows plus an offline evaluation framework.

---

## V2 — API Integration

**Status:** Completed

### Goal
Expose the existing shared RAG service over HTTP using FastAPI so external clients can query the chatbot without duplicating RAG logic or altering CLI behavior.

### Prerequisites
- V1 shared service initialization (`disuruhsuruh_rag.service.initialize_rag_pipeline`) and CWD-independent `Settings` (completed).

### Delivered Architecture & Outcome
1. **Service Wrapper Only**: FastAPI wraps `disuruhsuruh_rag.service` (`src/disuruhsuruh_rag/api/`) without duplicating RAG orchestration or auto-indexing on startup.
2. **Filtered Public Response**: `POST /chat` accepts `{"query": "..."}` (1–1,000 trimmed chars, extra fields rejected with `422`) and returns filtered public fields (`query`, `answer`, `status`, `sources` with `category`, `rank`, `similarity`).
3. **Non-Fatal Initialization & Separate Readiness**: Process-scoped initialization (`1` Uvicorn worker) separates `GET /health` (liveness) and `GET /ready` (readiness).
4. **Scoped Bearer Authentication**: Isolated `API_BEARER_TOKEN` (`secrets.compare_digest()`) applies to `POST /chat` only and fails closed (`401`).
5. **Sanitized Errors & Query Privacy**: Sanitized `422`/`401`/`503`/`502`/`500` responses without raw exception details or raw query logging, plus `LOG_LEVEL`-configured package logging.
6. **Targeted Concurrency Verification**: Investigated shared-state concurrency and added thread-safe double-checked locking to `BGEM3EmbeddingProvider._ensure_model_loaded()`, backed by concurrency and failure-recovery tests.

---

## V3 — Integration and Deployment

**Status:** In Progress

### Goal
Deploy the standalone V2 RAG API, integrate it with the DISURUHSURUH website backend, and verify end-to-end operation for prototype/demo use.

### Prerequisites
- V2 FastAPI wrapper implemented, tested, and verified (completed).

### Progress & Remaining Scope
- **Completed:**
  - Vector store abstraction (`BaseVectorStore`, `create_vector_store()`) and remote Qdrant integration (`QdrantVectorStore`, commit `09c8af4`) alongside existing local ChromaDB support.
  - Live Qdrant Cloud indexing and retrieval verification (`9` experimental FAQ entries).
  - Public deployment on Render Free (`https://disuruhsuruh-rag-api.onrender.com`, Blueprint `disuruhsuruh-rag-blueprint`, `2026-12-09`) with `/health`, `/ready`, `/chat`, `/docs`, and `/openapi.json` manually verified.
  - Website API Integration Handover completed (Base URL, endpoint contract, request/response examples, Node.js integration example, Swagger/OpenAPI URLs, and server-side Bearer token shared via private channel).
- **Pending / In Progress:**
  - Website Backend (Node.js/Express) integration with the deployed RAG API.
  - End-to-end website acceptance testing (not started).
  - Business-owner approval and re-indexing of official FAQ knowledge base content (replacing experimental FAQs).

---

## V4 — Improvement and Optimization

**Status:** Planned / Tentative

### Goal
Enhance retrieval accuracy, operational observability, reliability, and knowledge-base maintainability based on real usage and evaluation data.

### Candidate Scope (Non-Committed)
- Retrieval quality tuning, including empirical calibration of `retrieval_similarity_threshold` (currently `None` by default).
- Knowledge-base lifecycle improvements (e.g., streamlined FAQ updates, validation, and re-indexing workflows).
- Observability and structured metrics (latency, fallback rates, anonymized error tracking).
- Performance and reliability refinements (e.g., provider fallback/retry tuning, caching, or scaling beyond the single-worker MVP if needed).
