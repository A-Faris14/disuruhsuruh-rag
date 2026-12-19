# Final Technical Acceptance & Handover Documentation — DISURUHSURUH RAG Chatbot

**Repository:** `A-Faris14/disuruhsuruh-rag`  
**Deployed Commit:** `ca36a3e39c93f18747afd7f6459944e93fff2dba` (`ca36a3e`)  
**Public API Base URL:** `https://disuruhsuruh-rag-api.onrender.com`  
**Document Date:** `2026-12-10`

---

## 1. Project Overview

### Purpose & Business Context
The **DISURUHSURUH RAG Chatbot** is a modular Retrieval-Augmented Generation (RAG) backend service built for **DISURUHSURUH**, a local multi-service UMKM operating primarily in Samarinda, East Kalimantan. The business serves customer requests across:
- **Antar Barang** (motor delivery and pickup)
- **Titip Beli** (errand/shopping assistance)
- **Pickup** (pickup truck & driver service)
- **Cleaning** (Light, General, and Heavy Cleaning for homes, kos, and offices)
- **Cuci Tandon** (water tank cleaning)

In addition to service information, the chatbot assists customers with how to place orders, track receipts, pay via COD or QRIS, and request cancellations or refunds on the DISURUHSURUH website.

### Main System Capabilities
- Custom Python RAG orchestration (`src/disuruhsuruh_rag/`, no LangChain or LlamaIndex dependency).
- Multi-source structured `KnowledgeDocument` loading, validation, and processing alongside legacy FAQ backward compatibility.
- Configurable embedding providers (`gemini`, `openai`, `bge_m3`), vector stores (`chroma` local, `qdrant` remote Cloud), and LLM providers (`groq`, `gemini`, `openai`).
- Versioned Qdrant physical collections promoted atomically behind a stable logical alias (`disuruhsuruh_active`), retaining previous collections for rollback.
- Authenticated FastAPI REST API v1 (`disuruhsuruh_rag.api.main:app`) with readiness checks, sanitized public response projection, and inline citation stripping.
- Interactive and one-shot CLI (`python -m disuruhsuruh_rag.cli`) for local testing and explicit offline indexing.

### Backend vs. Frontend Responsibility Boundary

| Layer | Maintained In | Responsibilities |
|---|---|---|
| **Chatbot Backend (This Repo)** | `A-Faris14/disuruhsuruh-rag` (Render Free) | Document indexing, Qdrant vector retrieval, grounded LLM response generation, Bearer authentication, `/health` / `/ready` / `/chat` endpoints, public response sanitization. |
| **Website Backend & Frontend** | External website repository (Website / Frontend Team) | Public pages (`/`, `/order`, `/track/<nomor-resi>`), **Aidis** chat widget UI, order forms, server-side Node.js/Express proxy forwarding `/chat` requests with `API_BEARER_TOKEN`. |

> **Security Boundary:** `API_BEARER_TOKEN` must remain strictly server-side in the website backend and must never be embedded in browser/frontend code.

---

## 2. System Architecture

### Deployed Runtime Stack
- **API Framework:** FastAPI + Uvicorn (`uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port $PORT --workers 1`, Python `3.13.5`)
- **Embedding Provider:** Gemini `gemini-embedding-001` (`3072` dimensions)
- **Vector Store:** Qdrant Cloud via logical alias `disuruhsuruh_active` → physical collection `disuruhsuruh_gemini_gemini_embedding_001_3072_8ecbff_v_6822dbb5` (`Cosine` distance, `29` points)
- **LLM Provider:** Groq `openai/gpt-oss-120b` (`llm_temperature=0.0`, `llm_max_tokens=1536`)
- **Configuration & Packaging:** Pydantic Settings ([settings.py](../src/disuruhsuruh_rag/config/settings.py)), dependencies declared in [pyproject.toml](../pyproject.toml) (`requires-python >=3.10`).

### Request & RAG Runtime Flow

```mermaid
sequenceDiagram
    autonumber
    participant User as Customer Browser (Aidis Widget)
    participant WebBE as Website Backend (Server-Side)
    participant API as FastAPI API (Render)
    participant RAG as RAGPipeline & RetrievalEngine
    participant Emb as Gemini Embeddings
    participant Qdrant as Qdrant Cloud (disuruhsuruh_active)
    participant Groq as Groq LLM

    User->>WebBE: Submit customer question
    WebBE->>API: POST /chat (Authorization: Bearer API_BEARER_TOKEN)
    API->>API: verify_bearer_token() & ChatRequest validation
    API->>RAG: pipeline.answer(query)
    RAG->>Emb: Embed query (gemini-embedding-001)
    Emb-->>RAG: 3072-dim vector
    RAG->>Qdrant: Resolve alias disuruhsuruh_active & query top_k=3
    Qdrant-->>RAG: Ranked VectorSearchMatch docs
    RAG->>RAG: Build context + grounded prompt + System Instruction
    RAG->>Groq: generate_response(max_tokens=1536, temperature=0.0)
    Groq-->>RAG: STATUS line + grounded Indonesian answer
    RAG-->>API: RAGResponse (raw answer + full SourceReference list)
    API->>API: ChatResponse.from_rag_response() strips internal citations & projects PublicSource
    API-->>WebBE: HTTP 200 ChatResponse (query, answer, status, sources)
    WebBE-->>User: Display sanitized answer
```

### Key Subsystems
- **Startup Lifespan (`src/disuruhsuruh_rag/api/lifespan.py`):** Configures package logging (`LOG_LEVEL`), verifies `API_BEARER_TOKEN`, and runs `initialize_rag_pipeline(check_collection=True)`. Startup validates the active Qdrant alias target (`collection_exists`, `validate_collection`, `get_collection_count > 0`) and **never** runs automatic indexing. If initialization fails, `/health` remains `200` while `/ready` returns `503`.
- **Exception Sanitization (`src/disuruhsuruh_rag/api/exceptions.py`):** Maps invalid payloads/queries to `422`, unready pipeline to `503`, upstream embedding/LLM failures to `502`, and unexpected internal errors to `500` using static sanitized messages.
- **Public Response Projection (`src/disuruhsuruh_rag/api/models.py`):** `ChatResponse.from_rag_response()` projects `sources` into `PublicSource` (`category`, `rank`, `similarity`) and applies `_strip_public_citations()` to remove inline internal document IDs before returning the public HTTP payload.

---

## 3. Knowledge Base

### Official Knowledge Sources
All production knowledge is maintained in two `KnowledgeDocument` JSON files (replacing the legacy 9-entry experimental `faq.json` in Qdrant):

| File | Schema | Count | ID Range | `domain` | `status` |
|---|---|---:|---|---|---|
| [data/knowledge_base/business_kb.json](../data/knowledge_base/business_kb.json) | `KnowledgeDocument` | `14` | `BIZ-001`–`BIZ-014` | `business_services` | `official` |
| [data/knowledge_base/website_kb.json](../data/knowledge_base/website_kb.json) | `KnowledgeDocument` | `15` | `WEB-001`–`WEB-015` | `website_usage` | `official` |

*(Legacy [data/knowledge_base/faq.json](../data/knowledge_base/faq.json) with 9 experimental `FAQEntry` items remains in the repository for backward compatibility with default `KNOWLEDGE_BASE_FORMAT=faq` tests.)*

### Metadata Conventions & Source-of-Truth Rules
Defined in [src/disuruhsuruh_rag/knowledge_base/models.py](../src/disuruhsuruh_rag/knowledge_base/models.py):
- Required fields per document: `id`, `title`, `section`, `category`, `content`, `keywords`, `source`, `domain`, `audience` (`"customer"`), `status` (`"official"` or `"experimental"`), `version` (`>= 1`).
- Domain separation uses `domain` metadata (`business_services` vs. `website_usage`) inside one unified Qdrant collection (`disuruhsuruh_active`).
- **Strict Grounding & Anti-Hallucination Rules:** Prompt instructions ([src/disuruhsuruh_rag/rag/prompt.py](../src/disuruhsuruh_rag/rag/prompt.py)) require answering strictly from retrieved documents, distinguishing reference/estimate tariffs from final invoice prices, avoiding invented pricing or unconfirmed operational policies (such as post-22:00 night availability), and directing unconfirmed requests to the official DISURUHSURUH admin WhatsApp (`082253332220`).
- **Tariff Authoritative Source:** Complete pricing tables and conditions live exclusively in [business_kb.json](../data/knowledge_base/business_kb.json) (`BIZ-003`, `BIZ-005`, `BIZ-007`, `BIZ-009`, `BIZ-011`, `BIZ-012`) and are not duplicated here.

### KB Update & Safe Re-Indexing Summary
Updates are validated locally with `load_knowledge_documents_from_paths()`, indexed into a new versioned physical Qdrant collection via `--force-reindex --kb-format document` with multiple `--kb-path` flags, validated, and promoted atomically onto `disuruhsuruh_active` (see Section 8 for exact commands).

---

## 4. Evaluation and Verification

### Automated Unit & Integration Test Suite (Post-Phase 4 Sanitization)
Executed locally against commit `ca36a3e` dependencies/code:
- **Full pytest suite (`.\.venv\Scripts\pytest.exe`):** **`364 passed, 2 skipped`** in `22.29s` (0 failures).
  - The 2 skipped tests are opt-in live provider tests (`test_live_gemini_embedding` in `tests/test_embeddings.py`, `test_live_gemini_generation` in `tests/test_llm.py`).
- **API tests (`tests/test_api.py`):** **`37 passed`** in `7.40s` (uses FastAPI `TestClient` with mocked `RAGPipeline`/providers), including 9 new citation-sanitization test cases covering `[BIZ-007]`, `[WEB-003]`, `[ BIZ-009 ]`, `【WEB-009】`, `[FAQ001]`, `[FAQWEB-010]`, `[FAQ BIZ-013]`, parenthetical wrappers (`([WEB-001])`, `(lihat [BIZ-004])`, `(Referensi: [BIZ-009])`), Markdown links/lists preservation, and `RAGResponse` non-mutation.
- **Bytecode & diff hygiene (`compileall` and `git diff --check`):** Passed (exit code `0`).

### Controlled End-to-End Pipeline Evaluation (Phase 3C & Phase 3D Review)
Executed against the live Qdrant `disuruhsuruh_active` collection (29 documents), Gemini `gemini-embedding-001`, and Groq `openai/gpt-oss-120b` (`top_k=3`, `llm_max_tokens=1536`) over 17 standardized questions (Business Services, Website Usage, Cross-domain, and Out-of-domain / Insufficient Info):

| Metric | Phase 3A Baseline (`max_tokens=512`, legacy FAQ prompt) | Phase 3C / 3D Verified Result (`max_tokens=1536`, updated prompt) |
|---|---:|---:|
| **PASS** | 14 | **16** |
| **PARTIAL** | 1 (Q16 citation leak) | **1** (Q13 omitted pre-order Cleaning video requirement from `BIZ-009`) |
| **FAIL** | 2 (Q12, Q13 truncated) | **0** |
| **Truncated Answers** | 2 | **0** |
| **Citation Errors** | Multiple (`[FAQ001]`, `[FAQWEB-010]`, etc.) | **0** |

- **Phase 3D Final Review Verdict:** `READY FOR CHECKPOINT COMMIT` (`1329a5c`).

### Live Production API Smoke Tests (Phase 4B & Phase 4E)
Executed against `https://disuruhsuruh-rag-api.onrender.com`:
- **Phase 4B (deployed commit `1329a5c`):**
  - `GET /health` → `200` `{"status":"ok"}`; `GET /ready` → `200` `{"status":"ready"}`.
  - `POST /chat` (missing token & invalid Bearer token) → `401 Unauthorized`.
  - `POST /chat` authenticated Business, Website, and Out-of-Domain queries → all `200` (`answered` / `insufficient_context`).
  - **Result:** `SMOKE TEST PASSED`.
- **Phase 4E (final deployed commit `ca36a3e`, with public citation sanitization):**
  - Verified on Render dashboard: auto-deployed from GitHub push and `Live` (`1m 50s`).
  - `GET /health` → `200` (`1.82s`); `GET /ready` → `200` (`1.23s`).
  - `POST /chat` Test A (Business services) → `200`, `status="answered"`, `leaked_citations=[]`, `sources` metadata intact.
  - `POST /chat` Test B (Website ordering) → `200`, `status="answered"`, `leaked_citations=[]`, `sources` metadata intact.
  - `POST /chat` Test C (Out-of-domain: *"Siapa presiden pertama Indonesia?"*) → `200`, `status="insufficient_context"`, `leaked_citations=[]`, `sources` metadata intact.
  - **Result:** `DEPLOYMENT AND SMOKE TEST PASSED`.

### Public Website Integration Testing (External / Manual Scope)
- End-to-end manual website and **Aidis** widget acceptance tests (covering service inquiries, pricing, website ordering, coverage, out-of-domain questions, `Mobil Pickup` vs. `Pickup` service distinction, and UI follow-up context) live on the **website frontend/backend repository** maintained by the frontend team.
- **Verification status in this repository:** Not executed or recorded inside `A-Faris14/disuruhsuruh-rag`; therefore detailed live-website test logs are **unverified within this repository**. Note also that backend `/chat` v1 is single-turn stateless (`ChatRequest` accepts `{"query": "..."}` only, `extra="forbid"`), so any multi-turn follow-up context must be handled client-side before calling `/chat`.

---

## 5. Deployment and Operations

### Render Configuration ([render.yaml](../render.yaml) & [.python-version](../.python-version))
- **Service Name:** `disuruhsuruh-rag-api` (Blueprint `disuruhsuruh-rag-blueprint`)
- **Public URL:** `https://disuruhsuruh-rag-api.onrender.com`
- **GitHub Source:** `A-Faris14/disuruhsuruh-rag`, branch `main`
- **Plan / Region / Runtime:** `free` plan / `python` (`3.13.5`)
- **Build Command:** `pip install .`
- **Start Command:** `uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Health Check Path:** `/ready`
- **Auto-Deploy:** Enabled on pushes to `main` (verified for `1329a5c` and `ca36a3e`).
- **Authentication:** `POST /chat` requires `Authorization: Bearer <API_BEARER_TOKEN>`.
- **Render Free Operational Behavior:** Free instances spin down after inactivity; the first request after idle periods can experience a **cold-start delay of 50 seconds or longer**.

### Environment Variable Inventory (Names Only)

| Variable Name | Type | Notes |
|---|---|---|
| `ENVIRONMENT` | Non-secret | `production` (via `render.yaml`) |
| `LOG_LEVEL` | Non-secret | `INFO` (via `render.yaml`) |
| `VECTOR_STORE_PROVIDER` | Non-secret | `qdrant` (via `render.yaml`) |
| `EMBEDDING_PROVIDER` | Non-secret | `gemini` (via `render.yaml`) |
| `LLM_PROVIDER` | Non-secret | `groq` (via `render.yaml`) |
| `QDRANT_COLLECTION_ALIAS` | Non-secret (optional) | Unset on Render; defaults to `disuruhsuruh_active` in `settings.py` |
| `LLM_MAX_TOKENS` | Non-secret (optional) | Unset on Render; defaults to `1536` in `settings.py` |
| `QDRANT_URL` | Secret (`sync: false`) | Configured in Render Dashboard |
| `QDRANT_API_KEY` | Secret (`sync: false`) | Configured in Render Dashboard |
| `API_BEARER_TOKEN` | Secret (`sync: false`) | Configured in Render Dashboard |
| `GEMINI_API_KEY` | Secret (`sync: false`) | Configured in Render Dashboard |
| `GROQ_API_KEY` | Secret (`sync: false`) | Configured in Render Dashboard |

*(No secret values are stored in the repository or documented here.)*

---

## 6. API Contract (v1)

Derived directly from [api/models.py](../src/disuruhsuruh_rag/api/models.py), [api/routers/health.py](../src/disuruhsuruh_rag/api/routers/health.py), [api/routers/chat.py](../src/disuruhsuruh_rag/api/routers/chat.py), [api/exceptions.py](../src/disuruhsuruh_rag/api/exceptions.py), and `/openapi.json`:

### Endpoints
- **`GET /health`** (unauthenticated): Always returns HTTP `200` `{"status": "ok"}` while process is alive.
- **`GET /ready`** (unauthenticated): Returns HTTP `200` `{"status": "ready"}` when `API_BEARER_TOKEN` and `RAGPipeline` startup verification pass; otherwise HTTP `503` `{"status": "not_ready"}`.
- **`GET /docs` & `GET /openapi.json`**: Interactive Swagger UI and OpenAPI schema.
- **`POST /chat`** (Bearer auth required: `Authorization: Bearer <API_BEARER_TOKEN>`):
  - **Request (`ChatRequest`, `extra="forbid"`):**
    ```json
    {
      "query": "Apa saja layanan yang tersedia di DISURUHSURUH?"
    }
    ```
    - `query` must be a string with `1–1,000` characters after trimming whitespace. Extra fields or invalid values return `422` (`{"detail": "Invalid request payload."}`).
  - **Response (`ChatResponse`, HTTP `200`):**
    ```json
    {
      "query": "Apa saja layanan yang tersedia di DISURUHSURUH?",
      "answer": "...",
      "status": "answered",
      "sources": [
        {
          "category": "website_overview",
          "rank": 1,
          "similarity": 0.79
        }
      ]
    }
    ```
    - `status`: `"answered"` or `"insufficient_context"`.
    - `sources`: List of `PublicSource` objects exposing only `category`, `rank` (`>= 1`), and `similarity` (`float | null`). Internal `document_id` and raw metadata are omitted.
    - **Public Citation Stripping:** `ChatResponse.from_rag_response()` runs `_strip_public_citations()` so inline markers (`[BIZ-*]`, `[WEB-*]`, `[FAQ*]`, space-padded/fullwidth variants, and parenthetical citation wrappers) are removed from customer-facing `answer` text while internal `RAGResponse.answer` and `RAGResponse.sources` traceability remain untouched.
  - **Error Responses (`ErrorResponse`):**
    - `401`: `{"detail": "Invalid or missing authentication credentials."}` (+ `WWW-Authenticate: Bearer`)
    - `422`: `{"detail": "Invalid request payload."}` or `{"detail": "Invalid query."}`
    - `500`: `{"detail": "Internal server error."}` (unexpected internal failure)
    - `502`: Upstream embedding or LLM provider error/unavailable/empty response
    - `503`: `{"detail": "Service is not ready."}`

---

## 7. Limitations and Known Risks

1. **Render Free Cold Starts:** Free-tier web services spin down during inactivity; initial requests after idle periods may experience **50s+ latency**.
2. **Groq Free / On-Demand Rate Limits:** Rapid sequential bursts against `openai/gpt-oss-120b` can hit Groq's `8000` TPM rate limit (`429`), surfacing as sanitized HTTP `502` to API callers.
3. **Single-Turn Stateless API:** `POST /chat` accepts only `{"query": "..."}` (`extra="forbid"`) and retains no server-side conversation memory.
4. **External Frontend Ownership:** Website pages, Aidis widget UI, and the Node.js/Express backend proxy are maintained outside this repository by the frontend team.
5. **Business Knowledge Dependencies:** Chatbot answers depend strictly on `business_kb.json` and `website_kb.json`. Unconfirmed rules (e.g., fractional-km rounding, outside-Samarinda fees, post-22:00 night availability, cancellation fee amounts, unverified kecamatan list) require business-owner or admin (`082253332220`) confirmation.
6. **Production Transactional Verification Scope:** Per `website_kb.json` (`WEB-012`–`WEB-015`), website order/COD/QRIS/refund/cancel flows were covered by automated or browser test-environment simulations—**not** live real-money production transactions. Load/stress testing of the Render + Qdrant stack has also not been performed; this deployment must not be certified as high-availability commercial production.
7. **Minor Retrieval/Answer Notes:** In Phase 3C Q13, the cross-domain Cleaning response covered website booking steps and pricing formulas accurately (`PARTIAL`) but omitted the `BIZ-009` pre-order Cleaning video requirement; prompt/context internals still label chunks `ID FAQ:` internally (mitigated by `prompt.py` rules and stripped cleanly from public API answers by `_strip_public_citations()`).

---

## 8. Maintenance and Handover

### 1. Safely Updating Knowledge Base Files
1. Edit [data/knowledge_base/business_kb.json](../data/knowledge_base/business_kb.json) or [data/knowledge_base/website_kb.json](../data/knowledge_base/website_kb.json) only with business-owner / analyst-approved facts.
2. Preserve unique IDs (`BIZ-*`, `WEB-*`), valid `domain` (`business_services` or `website_usage`), `status: "official"`, and positive integer `version`.
3. Validate locally before indexing:
   ```powershell
   .\.venv\Scripts\python.exe -c "from disuruhsuruh_rag.knowledge_base import load_knowledge_documents_from_paths; docs = load_knowledge_documents_from_paths(['data/knowledge_base/business_kb.json', 'data/knowledge_base/website_kb.json']); print(len(docs))"
   ```

### 2. Re-Indexing & Qdrant Alias Promotion Workflow
Ensure `.env` points to the target Qdrant cluster (`VECTOR_STORE_PROVIDER=qdrant`, `QDRANT_URL`, `QDRANT_API_KEY`, `EMBEDDING_PROVIDER=gemini`, `GEMINI_API_KEY`), then rebuild and promote atomically:
```powershell
.\.venv\Scripts\python.exe -m disuruhsuruh_rag.cli --force-reindex --kb-format document --kb-path ./data/knowledge_base/business_kb.json --kb-path ./data/knowledge_base/website_kb.json
```
- Creates a new versioned physical collection (`..._v_<tag>`), validates point count/dimensions/cosine distance, and atomically creates or swaps `disuruhsuruh_active`.
- **Rollback Safety:** Previous physical collections (including legacy `disuruhsuruh_gemini_gemini_embedding_001_3072_8ecbff6b`) remain intact after promotion so `disuruhsuruh_active` can be switched back without re-embedding. Never manually create a physical collection named `disuruhsuruh_active`.

### 3. Running Automated Tests & Checks
```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
```

### 4. Operational Health & Deployment Checks
- **Health & Readiness:**
  - `GET https://disuruhsuruh-rag-api.onrender.com/health` → expect `200` `{"status":"ok"}`
  - `GET https://disuruhsuruh-rag-api.onrender.com/ready` → expect `200` `{"status":"ready"}` (allow 50s+ if waking from Render Free spin-down)
- **Deployment Status:** Check the Render dashboard (`disuruhsuruh-rag-api` → **Events** / **Deploys**) to verify auto-deploy succeeded and status is `Live`.

### 5. Secret Management Precautions
- Never commit `.env` or any real API keys/tokens to Git.
- Rotate `API_BEARER_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`, or `QDRANT_API_KEY` in the Render Dashboard (and sync `API_BEARER_TOKEN` with the Website Backend team) if exposure is ever suspected.

### 6. Handover Responsibility Matrix

| Task | Owner |
|---|---|
| KB content, pricing rules, & operational policy approval | **Business Owner / Project Analyst** |
| Updating JSON KBs, running `--force-reindex`, pytest, FastAPI/RAG code, Render & Qdrant config | **Backend / RAG Developer** |
| Website UI, Aidis chat widget, client-side session UX, Node.js/Express server-side `/chat` proxy & token storage | **Frontend / Website Team** |

---

## 9. Final Acceptance Summary

### Completed Milestones
- **Core RAG & Shared Service Layer (`76e403c`):** Decoupled pipeline, retrieval, embeddings, LLMs, and shared initialization.
- **FastAPI v1 & Packaging (`836c72f`, `00883bf`):** Authenticated REST interface, `/health` & `/ready` probes, clean-venv installation.
- **Qdrant Cloud & Render Deployment (`2e128c5`, `09c8af4`, `b16fa04`):** Remote vector store, Render Blueprint, initial deployment.
- **Official Multi-Source KB & Alias Lifecycle (`26ad838`–`854f9ed`):** `KnowledgeDocument` schema/loader, Business KB v1.0 (14 docs) + Website KB v1.0 (15 docs), atomic alias `disuruhsuruh_active` migration (29 docs).
- **Answer Completeness & Citation Grounding (`1329a5c`):** `llm_max_tokens=1536`, exact document-ID prompting, pricing disclaimers; Phase 3C/3D (`16 PASS, 1 PARTIAL, 0 FAIL`).
- **Public Citation Sanitization (`ca36a3e`):** Customer-facing `[BIZ-*]`/`[WEB-*]`/`[FAQ*]` markers stripped at `ChatResponse.from_rag_response()` while keeping internal traceability and `PublicSource` intact.

### Final Acceptance Status
- **Final Application Code Commit:** `ca36a3e39c93f18747afd7f6459944e93fff2dba` (subsequent documentation-only commit `da9d32d845f449daa9342db7ff1cfac38a77b26c` also auto-deployed cleanly to `Live` on Render)
- **Production Deployment Status:** `Live` on Render Free (`https://disuruhsuruh-rag-api.onrender.com`)
- **Automated Suite:** `364 passed, 2 skipped` (`tests/test_api.py`: `37 passed`)
- **Phase 4E Verdict:** `DEPLOYMENT AND SMOKE TEST PASSED`
- **Overall Acceptance Verdict:** **ACCEPTED FOR ACADEMIC/PROTOTYPE DEPLOYMENT & TEAM HANDOVER**, subject to the documented Free-tier cold-start/rate-limit constraints, stateless `/chat` v1 contract, and external website end-to-end acceptance testing by the frontend/website team.
