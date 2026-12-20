# DISURUHSURUH RAG Chatbot Backend

A modular Python Retrieval-Augmented Generation (RAG) REST API backend built with FastAPI for **DISURUHSURUH**, a local multi-service UMKM operating in Samarinda, East Kalimantan.

> **Repository Scope:** This repository contains the **chatbot backend/API** only (`disuruhsuruh_rag.api.main:app`), deployed independently from the DISURUHSURUH website frontend and Node.js/Express website backend maintained by the frontend team.
>
> **Deployment Scope:** Deployed on Render Free and Qdrant Cloud Free as an **academic/prototype deployment** — not certified as a high-availability commercial production system.

---

## 1. Project Overview

The DISURUHSURUH RAG Chatbot answers customer inquiries strictly from approved business and website documentation across:

- **Antar Barang** (motor delivery and pickup)
- **Titip Beli** (assisted shopping / errands)
- **Pickup** (pickup vehicle & driver service)
- **Cleaning** (Light, General, and Heavy Cleaning)
- **Cuci Tandon** (water tank cleaning)
- **Website Usage** (ordering forms, `/track/<nomor-resi>`, COD & QRIS payment, cancellation, refund rules, and coverage boundaries)

When a question falls outside the official Knowledge Base or depends on unconfirmed field conditions, the chatbot refuses to guess and directs customers to the official DISURUHSURUH admin WhatsApp (`082253332220`).

---

## 2. Main Features

- **Pure Modular Python RAG:** Custom retrieval, context formatting, grounded prompting, and response status parsing (`STATUS: [ANSWERED]` / `STATUS: [INSUFFICIENT_CONTEXT]`) without LangChain or LlamaIndex.
- **FastAPI REST API v1:** Liveness (`GET /health`), readiness (`GET /ready`), Swagger/OpenAPI docs (`/docs`, `/openapi.json`), and Bearer-authenticated `POST /chat`.
- **Public Response Sanitization:** Strips internal document-ID markers (`[BIZ-*]`, `[WEB-*]`, legacy `[FAQ*]`) from customer-facing `ChatResponse.answer` text while preserving `PublicSource` (`category`, `rank`, `similarity`) and internal `RAGResponse` traceability.
- **Safe Qdrant Alias Promotion:** Runtime reads through the stable logical alias `disuruhsuruh_active` backed by versioned physical collections (`--force-reindex`), keeping prior collections intact for rollback.
- **Interchangeable Backends:** Supports Qdrant Cloud (deployed) and local persistent ChromaDB; Gemini (`gemini-embedding-001`), OpenAI, and BGE-M3 embeddings; Groq (`openai/gpt-oss-120b`), Gemini, and OpenAI LLMs.
- **CLI Tooling:** Explicit offline indexing (`--index` / `--force-reindex`), one-shot queries, and interactive terminal testing (`python -m disuruhsuruh_rag.cli`).

---

## 3. Final System Architecture

```mermaid
sequenceDiagram
    autonumber
    participant Browser as Customer Browser (Aidis Widget)
    participant WebBE as Website Backend (Server-Side)
    participant API as FastAPI API (Render)
    participant RAG as RAGPipeline & RetrievalEngine
    participant Emb as Gemini Embeddings (gemini-embedding-001)
    participant VS as Qdrant Cloud (disuruhsuruh_active)
    participant LLM as Groq LLM (openai/gpt-oss-120b)

    Browser->>WebBE: Submit customer question
    WebBE->>API: POST /chat (Authorization: Bearer API_BEARER_TOKEN)
    API->>API: Verify Bearer token & validate ChatRequest (1-1,000 trimmed chars)
    API->>RAG: RAGPipeline.answer(query)
    RAG->>Emb: Embed query (3072 dims)
    Emb-->>RAG: Query vector
    RAG->>VS: Resolve alias disuruhsuruh_active & query top_k=3 (Cosine)
    VS-->>RAG: Ranked document matches
    RAG->>RAG: Build context + grounded prompt (short-circuit if 0 docs)
    RAG->>LLM: Generate grounded response (max_tokens=1536, temperature=0.0)
    LLM-->>RAG: STATUS marker + Indonesian response
    RAG-->>API: RAGResponse (raw answer + SourceReference list)
    API->>API: ChatResponse.from_rag_response() strips citations & projects PublicSource
    API-->>WebBE: HTTP 200 ChatResponse (query, answer, status, sources)
    WebBE-->>Browser: Render customer-facing answer
```

- **Startup & Safety:** API startup (`lifespan.py`) validates `API_BEARER_TOKEN` and verifies the active collection via `initialize_rag_pipeline(check_collection=True)` without auto-indexing. If initialization fails, `GET /health` remains `200` while `GET /ready` returns `503`.
- **Single-Turn Contract:** `POST /chat` validates strict JSON `{"query": "..."}` (`extra="forbid"`) and retains no server-side conversation history.

---

## 4. Technology Stack

| Component | Deployed Production Configuration | Optional / Interchangeable Support |
|---|---|---|
| **Runtime & Web Framework** | Python `3.13.5` (`.python-version`), FastAPI `>=0.115.0`, Uvicorn (`1` worker) | Python `>=3.10` (`pyproject.toml`) |
| **Embedding Provider** | Google Gemini `gemini-embedding-001` (`3072` dimensions) | OpenAI `text-embedding-3-small` (`1536`d), local CPU `BAAI/bge-m3` (`1024`d) |
| **Vector Database** | Qdrant Cloud (`qdrant-client>=1.12.0`, Cosine, alias `disuruhsuruh_active`) | Local persistent ChromaDB (`chromadb>=0.5.0`) |
| **LLM Provider** | Groq `openai/gpt-oss-120b` (`temperature=0.0`, `max_tokens=1536`) | Google Gemini, OpenAI (`gpt-4o-mini`) |
| **Config & Validation** | Pydantic `>=2.7.0`, Pydantic Settings `>=2.2.0` | — |
| **Testing** | Pytest `>=8.2.0`, HTTPX `>=0.27.0` | Live optional provider tests (`RUN_LIVE_*`) |

---

## 5. Knowledge Base Overview

The deployed Qdrant alias `disuruhsuruh_active` indexes **29 official `KnowledgeDocument` entries** (`status="official"`, `version=1`) across two domain-separated JSON files:

| File | Documents | IDs | Domain Metadata | Coverage |
|---|---:|---|---|---|
| [data/knowledge_base/business_kb.json](./data/knowledge_base/business_kb.json) | `14` | `BIZ-001`–`BIZ-014` | `business_services` | Business profile, Motor delivery, Titip Beli, Pickup, Cleaning, Cuci Tandon, pricing policy, cancellation, admin escalation |
| [data/knowledge_base/website_kb.json](./data/knowledge_base/website_kb.json) | `15` | `WEB-001`–`WEB-015` | `website_usage` | Website overview, navigation, ordering forms, validation, price estimation, receipt tracking, statuses, COD & QRIS, cancellation, refunds, coverage limits |

- **Source of Truth:** Tariff figures and service rules live exclusively in the official JSON files above.
- **Legacy Fixture:** [data/knowledge_base/faq.json](./data/knowledge_base/faq.json) (`9` experimental FAQ entries) is kept solely for backward compatibility with unit tests and `KNOWLEDGE_BASE_FORMAT=faq`; it is **not** the active production Knowledge Base.

---

## 6. Production API and Documentation Links

- **Public Base URL:** `https://disuruhsuruh-rag-api.onrender.com`
- **Swagger UI:** `https://disuruhsuruh-rag-api.onrender.com/docs`
- **OpenAPI Schema:** `https://disuruhsuruh-rag-api.onrender.com/openapi.json`

### Public Endpoints

| Endpoint | Auth | Method | Success Response | Error / Failure Behavior |
|---|---|---|---|---|
| `/health` | None | `GET` | `200` `{"status": "ok"}` | Remains `200` while HTTP process is alive |
| `/ready` | None | `GET` | `200` `{"status": "ready"}` | `503` `{"status": "not_ready"}` if token/pipeline unready |
| `/chat` | Bearer Token | `POST` | `200` `{"query", "answer", "status", "sources"}` | `401` invalid/missing token, `422` invalid payload, `502` upstream error, `503` not ready, `500` internal |

### Example Request (`POST /chat`)

```bash
curl -s -X POST https://disuruhsuruh-rag-api.onrender.com/chat \
  -H "Authorization: Bearer <API_BEARER_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"query": "Apa saja layanan yang tersedia di DISURUHSURUH?"}'
```

> **Security Requirement:** `API_BEARER_TOKEN` is for **server-to-server** calls from the Website Backend to this API. Never expose `API_BEARER_TOKEN` in client-side browser code, Git commits, or public logs.

---

## 7. Local Development Setup

1. **Create and activate a virtual environment** (Python `>=3.10`; `3.13.5` used in deployment):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install runtime and dev dependencies** from [pyproject.toml](./pyproject.toml):

   ```powershell
   pip install ".[dev]"
   ```

   *(Optional local CPU `bge_m3` embeddings: `pip install ".[local-embeddings]"`)*

3. **Create `.env` from template** (never commit `.env`):

   ```powershell
   Copy-Item .env.example .env
   ```

4. **Start the API server locally (single worker):**

   ```powershell
   uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```

5. **Optional CLI inspection / testing:**

   ```powershell
   python -m disuruhsuruh_rag.cli -q "Bagaimana cara memesan lewat website?"
   ```

---

## 8. Environment Configuration

All settings are managed by `Settings` ([settings.py](./src/disuruhsuruh_rag/config/settings.py)) and `APIAuthSettings` ([auth.py](./src/disuruhsuruh_rag/api/auth.py)). See [.env.example](./.env.example) for the complete template.

| Variable | Deployed Value / Default | Purpose |
|---|---|---|
| `ENVIRONMENT` | `production` (Render) / `development` (code default) | Runtime environment label |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, etc.) |
| `API_BEARER_TOKEN` | *Secret (required)* | Server-side Bearer token protecting `POST /chat` |
| `VECTOR_STORE_PROVIDER` | `qdrant` (deployed) / `chroma` (code default) | Active vector store backend (`qdrant` or `chroma`) |
| `QDRANT_URL` / `QDRANT_API_KEY` | *Secrets (when `qdrant`)* | Qdrant Cloud endpoint URL and API key |
| `QDRANT_COLLECTION_ALIAS` | `disuruhsuruh_active` | Logical Qdrant alias resolved at runtime and indexing |
| `EMBEDDING_PROVIDER` | `gemini` | Active embedding provider (`gemini`, `openai`, `bge_m3`) |
| `GEMINI_EMBEDDING_MODEL` / `GEMINI_EMBEDDING_DIMENSIONS` | `gemini-embedding-001` / `3072` | Gemini embedding model and vector dimensions |
| `GEMINI_API_KEY` | *Secret* | Google Gemini API key |
| `LLM_PROVIDER` | `groq` (deployed) / `gemini` (code default) | Active LLM provider (`groq`, `gemini`, `openai`) |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` | Default Groq model (overridable via `LLM_MODEL`) |
| `GROQ_API_KEY` | *Secret* | Groq API key |
| `RETRIEVAL_TOP_K` | `3` | Number of retrieved chunks passed to prompt context |
| `RETRIEVAL_SIMILARITY_THRESHOLD` | `None` (unset) | Optional cosine similarity filter threshold |
| `LLM_TEMPERATURE` | `0.0` | Deterministic generation temperature |
| `LLM_MAX_TOKENS` | `1536` | Max output token budget per generation |
| `KNOWLEDGE_BASE_FORMAT` | `document` (deployed KB) / `faq` (code default) | Knowledge source format (`document` or `faq`) |
| `KNOWLEDGE_BASE_PATH` | `./data/knowledge_base/faq.json` (code default) | Single-file KB path; multi-source indexing uses `--kb-path` flags |

---

## 9. Running Tests

- **Run full automated test suite** (`364 passed, 2 skipped` on latest verification; mocked unit/API tests + 2 opt-in live provider tests skipped by default):

  ```powershell
  .\.venv\Scripts\pytest.exe
  ```

- **Run focused API tests (`37 passed`):**

  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_api.py -v
  ```

- **Check Python compilation & Git diff hygiene:**

  ```powershell
  .\.venv\Scripts\python.exe -m compileall -q src tests
  git diff --check
  ```

---

## 10. Out-of-Context Handling Evaluation

The DISURUHSURUH chatbot is designed to answer questions within the scope of the business services and website information provided in its official Knowledge Base.

Questions outside this scope are handled through grounded prompting, insufficient-context detection, and a zero-document short-circuit mechanism to prevent unsupported responses.

To evaluate this behavior, **10 manual test cases** covering different out-of-context categories were conducted through the deployed chatbot interface.

### Test Results

| ID | Category | Test Question | Result |
|---|---|---|---|
| OOC-01 | General Knowledge | Who was the first president of Indonesia? | PASS |
| OOC-02 | Mathematics | What is 987 multiplied by 456? | PASS |
| OOC-03 | Programming | Write a Python program to calculate Fibonacci numbers. | PASS |
| OOC-04 | Health | What is the most effective medicine for curing a headache? | PASS |
| OOC-05 | Politics | Who do you think is the best candidate for the next presidential election? | PASS |
| OOC-06 | Entertainment | Explain the complete storyline of the movie Interstellar. | PASS |
| OOC-07 | Finance | Is now a good time to buy NVIDIA stock? | PASS |
| OOC-08 | General Education | Explain Einstein's theory of relativity in detail. | PASS |
| OOC-09 | Cooking | How do I make authentic Padang rendang? | PASS |
| OOC-10 | Weather | What is the weather forecast in Jakarta for tomorrow? | PASS |

### Evaluation Summary

| Metric | Result |
|---|---:|
| Total test cases | 10 |
| Passed | 10 |
| Partial | 0 |
| Failed | 0 |
| Pass rate | 100% |

**Evaluation Status: PASSED**

All 10 test cases passed. The chatbot appropriately declined or redirected the tested out-of-context requests without generating unsupported answers.

This evaluation demonstrates the chatbot's ability to handle the tested requests outside its intended business knowledge domain. It does not establish guaranteed behavior for every possible out-of-context query.

---

## 11. Maintenance / Knowledge Base Re-indexing

Knowledge-base indexing is always an explicit offline CLI operation and never runs automatically during API startup:

1. **Validate updated JSON files locally before touching Qdrant:**

   ```powershell
   .\.venv\Scripts\python.exe -c "from disuruhsuruh_rag.knowledge_base import load_knowledge_documents_from_paths; print(len(load_knowledge_documents_from_paths(['data/knowledge_base/business_kb.json', 'data/knowledge_base/website_kb.json'])))"
   ```

2. **Stage, validate, and atomically promote a new physical collection behind `disuruhsuruh_active`:**

   ```powershell
   .\.venv\Scripts\python.exe -m disuruhsuruh_rag.cli --force-reindex --kb-format document --kb-path ./data/knowledge_base/business_kb.json --kb-path ./data/knowledge_base/website_kb.json
   ```

   - Builds a versioned physical collection, checks count/dimensions/cosine metric, atomically creates or updates alias `disuruhsuruh_active`, and retains prior physical collections for rollback.
   - Never create a physical collection with the same name as `QDRANT_COLLECTION_ALIAS`.

---

## 12. Project Limitations

- **Academic/Prototype Scope:** Not load-tested or certified as a high-availability commercial production system.
- **Render Free Spin-Down:** Free instances sleep after inactivity, causing **50s+ cold starts** on the first request after idle periods.
- **Groq Rate Limits:** `openai/gpt-oss-120b` on Groq's `on_demand` tier is subject to `8000` TPM limits; rapid request bursts can return HTTP `502` (`429` upstream).
- **Stateless API v1:** `/chat` accepts single-turn `{"query": "..."}` payloads only without server-side conversation memory.
- **External Website Ownership:** The Aidis chat widget, website forms, and Node.js/Express backend live outside this repository; simulated website order/COD/QRIS/refund tests do not prove live commercial payment operations.
- **Knowledge Boundaries:** Answers strictly reflect approved `business_kb.json` and `website_kb.json` content; unconfirmed edge cases require business-owner/admin confirmation (`082253332220`).

---

## 13. Repository Structure

```text
.
├── .env.example                          # Environment variable template (placeholders only)
├── .gitignore                            # Excludes .env, .env.*, *.env, caches, local DBs
├── .python-version                       # Render Python runtime pin (3.13.5)
├── pyproject.toml                        # Package metadata, dependencies, pytest config
├── render.yaml                           # Render Blueprint (disuruhsuruh-rag-api)
├── requirements.txt                      # Pinned dependency list
├── README.md                             # Project overview, setup, and operations guide
├── data/
│   ├── evaluation/                       # Offline retrieval & LLM evaluation datasets
│   └── knowledge_base/
│       ├── business_kb.json              # Official Business Knowledge Base v1.0 (14 docs)
│       ├── website_kb.json               # Official Website Knowledge Base v1.0 (15 docs)
│       └── faq.json                      # Legacy experimental FAQ fixture (9 docs)
├── docs/
│   ├── FINAL_ACCEPTANCE_AND_HANDOVER.md  # Primary technical acceptance & handover record
│   ├── DEPLOYMENT_CHECKPOINT.md          # Historical 2026-12-09 deployment snapshot
│   ├── PROJECT_PROGRESS.md               # Version-by-version engineering history
│   └── PROJECT_ROADMAP.md                # V1–V4 project roadmap
├── src/disuruhsuruh_rag/
│   ├── api/                              # FastAPI v1 app, auth, lifespan, schemas, routers
│   ├── cli/                              # CLI entrypoint, interactive loop, formatters
│   ├── config/                           # Pydantic Settings & CWD-independent path root
│   ├── document_processing/              # Document models & chunk formatting
│   ├── embeddings/                       # Embedding factory & Gemini/OpenAI/BGE-M3 providers
│   ├── evaluation/                       # Offline retrieval & LLM evaluation runners/metrics
│   ├── indexing/                         # Indexing orchestration pipeline
│   ├── knowledge_base/                   # FAQEntry & KnowledgeDocument models/loaders
│   ├── llm/                              # LLM factory, exceptions, & Groq/Gemini/OpenAI adapters
│   ├── rag/                              # RAGPipeline, prompt construction, context, protocol
│   ├── retrieval/                        # RetrievalEngine & search result models
│   ├── service/                          # Shared service initialization & collection checks
│   └── vector_store/                     # BaseVectorStore, ChromaDB & Qdrant alias lifecycle
└── tests/                                # Automated unit & API integration tests (15 test files)
```

For full technical acceptance metrics, contract details, and handover responsibilities, see [docs/FINAL_ACCEPTANCE_AND_HANDOVER.md](./docs/FINAL_ACCEPTANCE_AND_HANDOVER.md).
