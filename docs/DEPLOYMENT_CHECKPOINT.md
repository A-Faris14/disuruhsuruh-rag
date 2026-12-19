# Deployment Checkpoint — DISURUHSURUH RAG Chatbot (Historical Baseline: 2026-12-09)

> **Historical Record Note:** This document preserves the initial **Milestone 4 public deployment checkpoint (`2026-12-09`, commit `b16fa04`)** when Qdrant held 9 experimental FAQ entries. For the final accepted project state (`29` official Knowledge Base documents behind alias `disuruhsuruh_active`, answer-completeness fixes `1329a5c`, public citation sanitization `ca36a3e`, and handover sign-off), see [FINAL_ACCEPTANCE_AND_HANDOVER.md](./FINAL_ACCEPTANCE_AND_HANDOVER.md).

## 1. Checkpoint Metadata
- **Project:** DISURUHSURUH RAG Chatbot
- **Repository:** `A-Faris14/disuruhsuruh-rag`
- **Checkpoint Date:** `2026-12-09`
- **Deployment Scope:** Public prototype / academic demo deployment (not production-hardened)
- **Public API Base URL:** `https://disuruhsuruh-rag-api.onrender.com`

---

## 2. Git Repository State (Pre-Documentation-Edit Baseline)
- **Branch:** `main`
- **Latest Verified Commit:** `b16fa04dc0891e51361b35269a610c56bc4da220` (`b16fa04` — `chore: align Render configuration with Qdrant`)
- **Remote `origin/main`:** `b16fa04dc0891e51361b35269a610c56bc4da220` (synchronized prior to Milestone 4 documentation edits)
- **Key Prior Milestones:**
  - `76e403c` — `refactor: extract shared RAG service initialization`
  - `836c72f` — `feat: add FastAPI v1 interface`
  - `00883bf` — `chore: finalize packaging and clean environment verification`
  - `2e128c5` — `feat: add Render deployment configuration`
  - `09c8af4` — `feat: add Qdrant vector store integration`
  - `b16fa04` — `chore: align Render configuration with Qdrant`

---

## 3. Deployment Architecture

```mermaid
sequenceDiagram
    autonumber
    participant FE as Website Frontend
    participant BE as Website Backend - Node.js/Express
    participant API as FastAPI RAG API on Render
    participant Pipe as RAGPipeline & RetrievalEngine
    participant Emb as Configured Embedding Provider
    participant VS as Configured Vector Store
    participant LLM as Configured LLM Provider

    FE->>BE: Submit customer question
    BE->>API: POST /chat (HTTPS + Server-Side Bearer Token)
    API->>API: Verify Bearer token & validate ChatRequest (1-1,000 trimmed chars)
    API->>Pipe: Execute RAGPipeline.answer(query)
    Pipe->>Pipe: Validate & strip query
    Pipe->>Emb: Generate query embedding (deployed: Gemini)
    Emb-->>Pipe: Query vector
    Pipe->>VS: Validate collection & query top-k vectors (deployed: Qdrant Cloud)
    VS-->>Pipe: Ranked VectorSearchMatch results
    Pipe->>Pipe: Optional threshold filter (short-circuit if 0 docs) & build context + grounded prompt
    Pipe->>LLM: Generate grounded answer with system instruction (deployed: Groq)
    LLM-->>Pipe: Raw response text with STATUS marker
    Pipe-->>API: Parse STATUS & return RAGResponse
    API-->>BE: Return ChatResponse (query, answer, status, sources)
    BE-->>FE: Render answer to user
```

### Architectural & Runtime Notes
- **Independent Service:** The Python FastAPI RAG API (`disuruhsuruh_rag.api.main:app`) is deployed independently from the Node.js/Express website backend and must not be merged into it.
- **Server-Side Integration:** The Node.js/Express website backend calls the RAG API over HTTPS; `API_BEARER_TOKEN` must remain strictly server-side and must never be exposed to browser/frontend code.
- **Accurate Dependency Boundaries:** `RetrievalEngine` and `RAGPipeline` orchestrate each provider call explicitly. The embedding provider generates query embeddings, the vector store only stores and retrieves vectors (it never calls Gemini or Groq), and the LLM provider generates the grounded response.
- **Configurable Providers & Vector Stores:** Although the Render deployment uses `VECTOR_STORE_PROVIDER=qdrant`, `EMBEDDING_PROVIDER=gemini`, and `LLM_PROVIDER=groq`, the codebase supports interchangeable backends (local ChromaDB vs. Qdrant Cloud; Gemini, OpenAI, and BGE-M3 embeddings; Groq, Gemini, and OpenAI LLMs).
- **Online Serving vs. Offline Indexing:** Offline indexing (`python -m disuruhsuruh_rag.cli --index`) embeds FAQ documents and upserts them into the vector store ahead of deployment. API startup uses `initialize_rag_pipeline(check_collection=True)` to validate the existing Qdrant collection without automatically indexing or mutating data.

---

## 4. Render Service Configuration
Defined in [render.yaml](../render.yaml) and [.python-version](../.python-version):
- **Render Web Service:** `disuruhsuruh-rag-api`
- **Render Blueprint:** `disuruhsuruh-rag-blueprint`
- **Deployment Status:** Deployed
- **Runtime / Plan / Branch:** `python` / `free` / `main`
- **Python Version Pin:** `3.13.5`
- **Build Command:** `pip install .`
- **Start Command:** `uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Uvicorn Worker Count:** `1`
- **Health Check Path:** `/ready`

---

## 5. Environment Variable Inventory (Names Only)

| Variable | Classification | Configured Via |
|---|---|---|
| `ENVIRONMENT` | Non-secret (`production`) | `render.yaml` |
| `LOG_LEVEL` | Non-secret (`INFO`) | `render.yaml` |
| `VECTOR_STORE_PROVIDER` | Non-secret (`qdrant`) | `render.yaml` |
| `EMBEDDING_PROVIDER` | Non-secret (`gemini`) | `render.yaml` |
| `LLM_PROVIDER` | Non-secret (`groq`) | `render.yaml` |
| `QDRANT_URL` | Secret (`sync: false`) | Render Dashboard |
| `QDRANT_API_KEY` | Secret (`sync: false`) | Render Dashboard |
| `API_BEARER_TOKEN` | Secret (`sync: false`) | Render Dashboard |
| `GEMINI_API_KEY` | Secret (`sync: false`) | Render Dashboard |
| `GROQ_API_KEY` | Secret (`sync: false`) | Render Dashboard |

*No secret values are stored in the repository.*

---

## 6. Qdrant Cloud Integration Overview
- **Vector Store Implementation:** `QdrantVectorStore` ([vector_store/qdrant.py](../src/disuruhsuruh_rag/vector_store/qdrant.py)), selected via `create_vector_store()` when `VECTOR_STORE_PROVIDER=qdrant`.
- **Embedding & Collection Identity:** Gemini `gemini-embedding-001` (`3072` dimensions), cosine distance, collection `disuruhsuruh_gemini_gemini_embedding_001_3072_8ecbff6b`.
- **Indexed Records:** `9` experimental FAQ documents (`FAQ001`–`FAQ009`), preserving `document_id`, document text, and FAQ metadata in Qdrant payloads.

---

## 7. Public API URL & Endpoint List
- **Base URL:** `https://disuruhsuruh-rag-api.onrender.com`
- **`GET /health`:** Public liveness endpoint (`200 OK`, `{"status": "ok"}`).
- **`GET /ready`:** Public readiness endpoint (`200 OK` `{"status": "ready"}` when initialized; `503` `{"status": "not_ready"}` otherwise).
- **`POST /chat`:** Bearer-authenticated chat endpoint accepting `{"query": "..."}` (1–1,000 trimmed chars, extra fields rejected with `422`) and returning filtered public fields (`query`, `answer`, `status`, `sources` with `category`, `rank`, `similarity`).
- **`GET /docs` & `GET /openapi.json`:** Public Swagger UI and OpenAPI schema endpoints.

---

## 8. Authentication Model
- **Mechanism:** Static Bearer token (`API_BEARER_TOKEN`) validated on `POST /chat` via `secrets.compare_digest()` ([api/auth.py](../src/disuruhsuruh_rag/api/auth.py)).
- **Isolation:** Separated from CLI/RAG settings and LLM/embedding provider keys; provider auth failures map to `502`, never client `401`.
- **Client Handling:** Fails closed (`401 Unauthorized` + `WWW-Authenticate: Bearer`) when missing, malformed, or invalid; `API_BEARER_TOKEN` stays server-side in the website backend.

---

## 9. Automated Tests Executed Locally
Executed on `2026-12-09` against commit `b16fa04` using `.venv`:
- **Full pytest suite** (`.venv\Scripts\python.exe -m pytest -q`): **264 passed, 2 skipped, 0 failed** in `18.56s`.
  - The 2 skipped tests are optional live integration tests (`test_live_gemini_embedding` in `tests/test_embeddings.py` and the live LLM test in `tests/test_llm.py`) gated behind explicit opt-in environment flags.
- **Bytecode/syntax check** (`.venv\Scripts\python.exe -m compileall -q src tests`): exited with code `0`.

*Note: Automated API tests use FastAPI `TestClient` with mocked pipeline/provider dependencies.*

---

## 10. Manual Public Deployment Verification (`2026-12-09`)
Executed manually against `https://disuruhsuruh-rag-api.onrender.com`:

| Check / Endpoint | Outcome | Details |
|---|---|---|
| `GET /health` | **Passed** | `200 OK`, `{"status": "ok"}` |
| `GET /ready` | **Passed** | `200 OK`, `{"status": "ready"}` |
| `POST /chat` (valid token, domain query) | **Passed** | `200 OK`, `status: "answered"` with relevant FAQ retrieval |
| `POST /chat` (valid token, OOD query: `"Siapa presiden pertama Indonesia?"`) | **Passed** | `200 OK`, `status: "insufficient_context"`, referred user to official admin without fabrication |
| `POST /chat` (missing token) | **Passed** | `401 Unauthorized` |
| `POST /chat` (invalid token) | **Passed** | `401 Unauthorized` |
| Response encoding inspection | **Passed** | Raw HTTP response bytes decoded as UTF-8 produced valid Unicode characters (apparent mojibake in PowerShell's default `.Content` display was a local display/decoding artifact; API encoding implementation was unchanged) |

---

## 11. Swagger / OpenAPI Availability
Manually verified accessible on `2026-12-09`:
- Swagger UI: `https://disuruhsuruh-rag-api.onrender.com/docs`
- OpenAPI Schema: `https://disuruhsuruh-rag-api.onrender.com/openapi.json`

---

## 12. Knowledge Base Status and Limitations
- The Qdrant Cloud collection contains **9 experimental/temporary FAQ entries** (`source="temporary_faq"`, `status="experimental"`).
- These entries have **not** all been officially approved by the DISURUHSURUH business owner.
- Known unverified/disputed business details (must not be treated as official):
  - Operating hours
  - *Antar Barang* pricing examples
  - *Titip Beli* additional fees
  - *Bersih-Bersih* pricing
  - Cancellation fee/policy

---

## 13. Render Free and Qdrant Free Limitations
- **Render Free spin-down & cold start:** The service may spin down after inactivity; the first request after inactivity may experience a cold start of **50 seconds or longer**.
- **Qdrant Cloud Free limits:** Subject to Qdrant Cloud Free tier inactivity and resource limitations.
- **Verification scope:** Manual checks confirm functional availability for demo/academic prototype usage only; **load testing, stress testing, and production-readiness certification have not been performed**. The service must not be described as highly available or production-hardened.

---

## 14. Website Integration Handover Status
Shared with the website developer/team member:
- Public API Base URL (`https://disuruhsuruh-rag-api.onrender.com`)
- API endpoint contract, request/response examples, and Node.js integration example
- Swagger (`/docs`) and OpenAPI (`/openapi.json`) URLs
- `API_BEARER_TOKEN` sent separately via private channel

Current status:
- **API deployment:** COMPLETED
- **API handover:** COMPLETED
- **Website integration (Node.js/Express backend):** PENDING / IN PROGRESS
- **Website end-to-end acceptance testing:** NOT STARTED

---

## 15. Checks Not Yet Performed & Next Milestone
- **Not yet performed:**
  - Website backend-to-RAG-API end-to-end acceptance testing.
  - Concurrency / load / stress testing against the deployed Render + Qdrant Cloud stack.
  - Owner sign-off and re-indexing of official production FAQ content.
  - Empirical calibration of `retrieval_similarity_threshold`.
- **Next milestone:** Complete Website Backend (Node.js/Express) integration and run end-to-end website acceptance testing, followed by business-owner FAQ approval and re-indexing.
