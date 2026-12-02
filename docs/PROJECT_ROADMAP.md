# Project Roadmap — DISURUHSURUH RAG Chatbot

This document outlines the forward-looking development direction for the **DISURUHSURUH RAG Chatbot** at a major-version level. It complements [README.md](../README.md) (overview and basic usage) and [PROJECT_PROGRESS.md](./PROJECT_PROGRESS.md) (historical progress and current state).

This roadmap is a living plan and may evolve as technical findings, business needs, and verification results emerge.

---

## Version Overview

| Version | Title | Status |
|---|---|---|
| **V1** | CLI-Based RAG Foundation | **Completed** |
| **V2** | API Integration | **Planned / Design Stage** |
| **V3** | Integration and Deployment | **Planned / Tentative** |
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

**Status:** Planned / Design Stage (no API code implemented yet)

### Goal
Expose the existing shared RAG service over HTTP using FastAPI so external clients can query the chatbot without duplicating RAG logic or altering CLI behavior.

### Prerequisites
- V1 shared service initialization (`disuruhsuruh_rag.service.initialize_rag_pipeline`) and CWD-independent `Settings` (completed).

### Agreed Design Decisions
1. **Service Wrapper Only**: FastAPI wraps `disuruhsuruh_rag.service` rather than reimplementing RAG orchestration. Knowledge-base indexing remains an explicit operation; API startup must not auto-index.
2. **Filtered Public Response**: `POST /chat` accepts `{"query": "..."}` (backend manages provider/model selection) and returns a filtered public response rather than exposing the full internal `RAGResponse` (protecting internal retrieval/provider metadata).
3. **Non-Fatal Initialization & Separate Readiness**: Process-scoped pipeline initialization (1 Uvicorn worker MVP) must not terminate the server if initialization fails; `GET /health` (liveness) and `GET /ready` (readiness) remain separate, with `/ready` reporting unavailable when uninitialized or failed.
4. **Scoped Bearer Authentication**: Bearer token authentication is isolated from CLI configuration and applies to `POST /chat` only.
5. **Sanitized Errors & Query Privacy**: Public API errors must be sanitized (never exposing raw `str(exc)`), provider authentication errors must not be mapped to client Bearer `401` errors, and raw user queries must not be logged by default.
6. **Targeted Concurrency Verification**: Investigate and fix specific shared-state or thread-safety issues (e.g., lazy model loading or client thread-safety) rather than adding unnecessary global locks.

### Expected Scope & Outcome
- Add `fastapi` dependency and create `src/disuruhsuruh_rag/api/`.
- Implement isolated API configuration, lifespan initialization/readiness state, Bearer auth dependency, sanitized exception handlers, and `GET /health`, `GET /ready`, `POST /chat`.
- Add automated unit/integration tests covering endpoints, readiness lifecycle, auth isolation, error sanitization, metadata filtering, non-auto-indexing startup, and concurrency behavior.

---

## V3 — Integration and Deployment

**Status:** Planned / Tentative

### Goal
Integrate the V2 API with the DISURUHSURUH website or other client applications and prepare the service for production operation.

### Prerequisites
- V2 FastAPI wrapper implemented, tested, and verified.

### Candidate Scope
- Client integration between the separate DISURUHSURUH web application/backend and the RAG API, maintaining strict boundary separation between FAQ Q&A and business/transactional logic.
- Deployment packaging, environment configuration, and process management suited for the chosen hosting environment (no specific platform assumed yet).
- Production operational readiness (CORS/network boundaries, secret management, health-check wiring, and startup/indexing runbooks).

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
