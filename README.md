# Disuruhsuruh RAG Chatbot Prototype

An experimental Retrieval-Augmented Generation (RAG) chatbot developed for an Indonesian UMKM called **Disuruhsuruh**.

The chatbot answers customer service inquiries regarding:
- **Antar Barang** (Delivery Services)
- **Titip Beli** (Assisted Shopping / Errands)
- **Bersih-Bersih** (Cleaning Services)
- General business information and service procedures

> **Important Policy**: The chatbot strictly avoids hallucinating business policies, pricing, coverage areas, operating hours, or unconfirmed details by retrieving relevant factual documents from verified knowledge sources.

---

## 1. Technical Decisions & Architecture

- **Language & Runtime**: Python 3.10+ (pure Python with modular components).
- **Interfaces**: Command Line Interface (CLI) and FastAPI REST API (`disuruhsuruh_rag.api.main:app`).
- **Knowledge Base Storage**: Structured JSON format (`9` experimental/temporary FAQs currently indexed; not yet fully business-owner approved).
- **Vector Database**: Configurable via `VECTOR_STORE_PROVIDER` — **ChromaDB** (default for local persistence) or **Qdrant Cloud** (`qdrant-client`, used for the deployed API).
- **Modularity & Decoupling**: Interfaces and abstraction layers keep embedding providers, vector storage, retrieval strategies, and LLM backends interchangeable.
- **Framework Constraint**: Pure, modular Python design without heavyweight orchestration frameworks (no LangChain, no LlamaIndex).
- **Candidate Providers**:
  - *Embedding Candidates*: Gemini Embedding, OpenAI `text-embedding-3-small`, BAAI `BGE-M3`.
  - *LLM Candidates*: Google Gemini, Groq, OpenAI.

### High-Level Architecture & Runtime Data Flow

#### Online Query Flow (API Request Handling)

```mermaid
sequenceDiagram
    autonumber
    participant FE as Website Frontend
    participant BE as Website Backend - Node.js/Express
    participant API as FastAPI /chat
    participant Pipe as RAGPipeline & RetrievalEngine
    participant Emb as Embedding Provider
    participant VS as Vector Store
    participant LLM as LLM Provider

    FE->>BE: Submit customer question
    BE->>API: POST /chat (HTTPS + Server-Side Bearer Token)
    API->>API: Verify Bearer token & validate ChatRequest (1-1,000 trimmed chars)
    API->>Pipe: Execute RAGPipeline.answer(query)
    Pipe->>Pipe: Validate & strip query
    Pipe->>Emb: Generate query embedding (deployed: Gemini)
    Emb-->>Pipe: Query vector
    Pipe->>VS: Validate collection & retrieve top-k vectors (deployed: Qdrant Cloud)
    VS-->>Pipe: Ranked matches
    Pipe->>Pipe: Optional threshold filter (short-circuit if 0 docs), build context & grounded prompt
    Pipe->>LLM: Generate grounded answer with system instruction (deployed: Groq)
    LLM-->>Pipe: Raw response with STATUS marker
    Pipe-->>API: Parse STATUS & return RAGResponse
    API-->>BE: Return ChatResponse (query, answer, status, sources)
    BE-->>FE: Display answer to user
```

- **Configurable Dependencies**: `RAGPipeline` and `RetrievalEngine` orchestrate calls to interchangeable backends configured via environment variables — `VECTOR_STORE_PROVIDER` (`chroma` local persistence or `qdrant` remote Qdrant Cloud), `EMBEDDING_PROVIDER` (`gemini`, `openai`, or `bge_m3`), and `LLM_PROVIDER` (`groq`, `gemini`, or `openai`). The vector store only stores and retrieves vectors and never calls the embedding or LLM providers.
- **Offline Knowledge-Base Indexing (Separate CLI Step)**: `python -m disuruhsuruh_rag.cli --index` (or `--force-reindex`) validates `faq.json`, embeds FAQ documents using the configured embedding provider, and upserts vectors and payloads into the configured vector store. API startup checks collection readiness (`check_collection=True`) without auto-indexing.

For full project status, roadmap, and deployment verification records, see [docs/PROJECT_PROGRESS.md](./docs/PROJECT_PROGRESS.md), [docs/PROJECT_ROADMAP.md](./docs/PROJECT_ROADMAP.md), and [docs/DEPLOYMENT_CHECKPOINT.md](./docs/DEPLOYMENT_CHECKPOINT.md).

---

## 2. Project Directory Structure

```text
.
├── data/
│   ├── chromadb/               # Persistent ChromaDB data (git-ignored)
│   └── knowledge_base/         # Knowledge base files
│       └── faq.json            # Temporary experimental FAQ dataset
│
├── src/
│   └── disuruhsuruh_rag/
│       ├── __init__.py
│       ├── config/             # Centralized settings and environment validation
│       │   ├── __init__.py
│       │   └── settings.py
│       ├── knowledge_base/     # Knowledge base models, loader, and validation
│       │   ├── __init__.py
│       │   ├── models.py       # FAQEntry Pydantic model
│       │   ├── loader.py       # JSON loading with error handling
│       │   └── validators.py   # Collection integrity checks & warnings
│       ├── document_processing/# Document models & transformation logic
│       │   ├── __init__.py
│       │   ├── models.py       # ProcessedDocument model & metadata primitives
│       │   └── processor.py    # FAQ-to-Document transformation functions
│       ├── embeddings/         # Embedding provider abstraction, factory, and adapters
│       │   ├── __init__.py
│       │   ├── base.py         # AbstractEmbeddingProvider base class & validators
│       │   ├── models.py       # Protocol, metadata models, and exceptions
│       │   ├── factory.py      # create_embedding_provider factory function
│       │   └── providers/
│       │       ├── __init__.py
│       │       ├── gemini.py   # GeminiEmbeddingProvider (gemini-embedding-001)
│       │       ├── openai.py   # OpenAIEmbeddingProvider (text-embedding-3-small)
│       │       └── bge_m3.py   # BGEM3EmbeddingProvider (BAAI/bge-m3, CPU, lazy)
│       ├── vector_store/       # Persistent ChromaDB client and collection management
│       │   ├── __init__.py
│       │   ├── chroma.py       # ChromaVectorStore implementation with explicit embeddings
│       │   ├── collection.py   # Collection naming strategy & cosine metric validation
│       │   └── models.py       # CollectionInfo and VectorStore exceptions
│       ├── indexing/           # Knowledge base indexing orchestration pipeline
│       │   ├── __init__.py
│       │   ├── models.py       # IndexingResult data model
│       │   └── pipeline.py     # index_knowledge_base() orchestration logic
│       ├── retrieval/          # Semantic search and relevance ranking logic
│       │   ├── __init__.py
│       │   ├── engine.py       # RetrievalEngine implementation using ChromaDB queries
│       │   └── models.py       # RetrievedDocument and RetrievalResponse data models
│       ├── llm/                # LLM provider abstraction, factory, and adapters
│       │   ├── __init__.py
│       │   ├── base.py         # AbstractLLMProvider base class & parameter validators
│       │   ├── exceptions.py   # Exception hierarchy & credential sanitization
│       │   ├── factory.py      # create_llm_provider centralized factory
│       │   ├── models.py       # BaseLLMProvider protocol, LLMMetadata, LLMResponse
│       │   └── providers/
│       │       ├── __init__.py
│       │       ├── gemini.py   # GeminiLLMProvider (google-genai SDK)
│       │       ├── groq.py     # GroqLLMProvider (groq SDK)
│       │       └── openai.py   # OpenAILLMProvider (openai SDK)
│       ├── rag/                # End-to-end RAG pipeline orchestration
│       │   ├── __init__.py
│       │   ├── context.py      # Context formatting & boundary preservation
│       │   ├── exceptions.py   # RAG pipeline exception hierarchy
│       │   ├── models.py       # RAGResponse, SourceReference, ResponseStatus
│       │   ├── pipeline.py     # RAGPipeline central orchestrator
│       │   └── prompt.py       # Grounded prompt & system instruction construction
│       └── cli/                # Command-line interface and error handling
│           ├── __init__.py
│           ├── __main__.py     # Module execution entrypoint (python -m disuruhsuruh_rag.cli)
│           ├── app.py          # Interactive loop and one-shot execution logic
│           ├── exceptions.py   # CLI-specific exception definitions
│           ├── formatter.py    # Indonesian terminal output formatting
│           ├── initialization.py # Startup preflight and component assembly
│           └── main.py         # Argparse parser and dispatch
│
├── tests/                      # Automated test suite
│   ├── __init__.py
│   ├── test_config.py          # Configuration and environment tests
│   ├── test_knowledge_base.py  # Knowledge base schema and loader tests
│   ├── test_document_processing.py # Document processing transformation tests
│   ├── test_embeddings.py      # Embedding provider and factory tests
│   ├── test_vector_store.py    # ChromaDB persistent store and collection tests
│   ├── test_indexing.py        # End-to-end knowledge base indexing pipeline tests
│   ├── test_retrieval.py       # Semantic retrieval engine tests
│   ├── test_llm.py             # LLM provider abstraction & adapter tests
│   ├── test_rag.py             # RAG pipeline orchestration & grounding tests
│   └── test_cli.py             # CLI commands, interactive chat & error handling tests



│
├── .env.example                # Example environment variables template
├── .gitignore                  # VCS exclusion rules (credentials, cache, db)
├── pyproject.toml              # Standard Python packaging configuration
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
```

### Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `config` | Centralized loading, type-coercion, and validation of runtime settings using Pydantic Settings. |
| `knowledge_base` | Loading, schema validation, duplicate checks, and structured representation of FAQ JSON data. |
| `document_processing` | Splitting, chunking, and preparing documents into indexable text units with metadata. |
| `embeddings` | Common embedding contract and specific provider implementations (Gemini, OpenAI, BGE-M3). |
| `vector_store` | Persistence, indexing, and similarity query interfaces on top of ChromaDB. |
| `retrieval` | Candidate fetching, score filtering, and context packaging for the generator. |
| `llm` | Client abstraction for generation calls (Gemini, Groq, OpenAI) with strict temperature control. |
| `rag` | Orchestrating document retrieval, prompt assembly, and answer synthesis. |
| `cli` | Command-line interface handling user interaction and conversational loop. |

---

## 3. Knowledge Base & FAQ Data Specification

### A. FAQ Schema

Each FAQ entry in `data/knowledge_base/faq.json` conforms to the following schema:

| Field | Type | Description | Validation Constraints |
| :--- | :--- | :--- | :--- |
| `id` | `str` | Unique identifier (e.g., `FAQ001`) | Non-empty string, trimmed, must be unique across dataset |
| `category` | `str` | Service or operational category | Non-empty string, trimmed |
| `question` | `str` | Customer question text | Non-empty string, trimmed |
| `answer` | `str` | Verified factual response | Non-empty string, trimmed |
| `keywords` | `List[str]` | Search and matching keywords | List of non-empty, trimmed strings |
| `source` | `str` | Provenance of the record | Non-empty string, trimmed (e.g., `temporary_faq`) |
| `status` | `str` | Data status flag | Must be exactly `"experimental"` or `"official"` |
| `version` | `int` | Document version | Positive integer (`>= 1`) |

### B. Notice on Temporary Experimental Dataset

> [!NOTE]
> The default dataset located at `data/knowledge_base/faq.json` is a **temporary, experimental dataset** designed strictly for initial development and testing of the RAG pipeline.
> - It contains basic assumptions regarding service categories (**Antar Barang**, **Titip Beli**, **Bersih-Bersih**) and general order procedures.
> - It **does not** contain official business policies, finalized pricing, service coverage boundaries, exact operating hours, or specific guarantees.
> - All temporary entries are marked with `"source": "temporary_faq"` and `"status": "experimental"`.

### C. Replacing with Official UMKM Information

When official FAQ data from Disuruhsuruh becomes available:
1. Update `data/knowledge_base/faq.json` (or supply a new file path via `KNOWLEDGE_BASE_PATH` in `.env`).
2. Ensure each entry conforms to the schema above, setting `"source": "official"` and `"status": "official"`.
3. Run the validation suite to ensure collection integrity:
   ```bash
   pytest tests/test_knowledge_base.py
   ```

---

## 4. Embedding Subsystem & Providers

### A. Supported Providers and Models

The embedding subsystem provides a unified, provider-agnostic interface (`embed_documents` and `embed_query`). It supports three primary candidate providers:

| Provider | Model Identifier | Default Dimensions | Execution Mode | Dependency |
| :--- | :--- | :--- | :--- | :--- |
| **Gemini** | `gemini-embedding-001` | 3072 | Cloud API (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) | `google-genai` |
| **OpenAI** | `text-embedding-3-small` | 1536 | Cloud API (`dimensions` parameter supported) | `openai` |
| **BGE-M3** | `BAAI/bge-m3` | 1024 | Local CPU Inference (Lazy loaded) | `sentence-transformers`, `torch` |

> [!WARNING]
> **Vector Space Incompatibility**: Vectors generated from different embedding models cannot be combined or compared in the same vector space. If you switch `EMBEDDING_PROVIDER` (e.g. from `gemini` to `openai`), the entire knowledge base must be re-embedded and indexed into a separate collection before performing retrieval.

### B. Provider Configuration

Configure the active provider in `.env`:

```env
# Choose provider: gemini | openai | bge_m3
EMBEDDING_PROVIDER=gemini

# Gemini Configuration
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIMENSIONS=3072
GEMINI_API_KEY=your_gemini_api_key_here

# OpenAI Configuration
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_DIMENSIONS=1536
OPENAI_API_KEY=your_openai_api_key_here

# BGE-M3 Local Configuration (No API key needed)
BGE_M3_MODEL=BAAI/bge-m3
BGE_M3_DIMENSIONS=1024
```

### C. Installing Optional BGE-M3 Dependencies

For local CPU inference using `BAAI/bge-m3`:
```bash
pip install sentence-transformers torch
# or using package extras:
pip install -e ".[local-embeddings]"
```

---

## 5. ChromaDB & Knowledge Base Indexing Pipeline

### A. Vector Storage Architecture & Explicit Embeddings
The vector database layer uses local persistent ChromaDB storage (default directory: `./data/chromadb`).

> [!IMPORTANT]
> **Explicit Embedding Management**: ChromaDB's automatic embedding generation is disabled (`embedding_function=None`). All embeddings are generated solely by the Part 4 embedding subsystem and supplied explicitly during `upsert`. This ensures consistency, control, and multi-provider compatibility.

### B. Collection Naming Strategy & Collision Prevention
Collections are segregated dynamically and protected against collisions using a deterministic 8-character SHA-256 identity hash computed from `(provider, model_name, dimensions)`:
- Format: `disuruhsuruh_{provider}_{sanitized_model}_{dimensions}_{hash8}`
- Examples:
  - `disuruhsuruh_gemini_gemini_embedding_001_3072_8ecbff6b`
  - `disuruhsuruh_openai_text_embedding_3_small_1536_97645f7c`
  - `disuruhsuruh_bge_m3_bge_m3_1024_ad61f77f`
- Collection distance metric is explicitly enforced as **Cosine** (`{"hnsw:space": "cosine"}`).
- **Collision Resistance**: Different models or dimensions with identical prefix characters or truncated names will produce completely distinct collection names due to the preserved hash suffix. All names strictly comply with ChromaDB's 3–63 character limit.

> [!WARNING]
> Changing the embedding model or dimension count automatically maps to a separate collection. Vectors from different embedding spaces cannot be mixed. When changing models, the knowledge base must be re-indexed into the new collection.

### C. Indexing Workflow & Batch Processing
The orchestration function `index_knowledge_base()` executes:
1. Loading FAQ records from JSON (`src/disuruhsuruh_rag/knowledge_base/loader.py`).
2. Transforming entries into Question-Answer `ProcessedDocument`s (`src/disuruhsuruh_rag/document_processing/processor.py`).
3. Generating explicit embeddings in configurable batches (default `batch_size=16`).
4. Upserting document texts, IDs, primitive metadata, and vectors into the target ChromaDB collection.
5. Reporting a structured `IndexingResult`.

### D. Normal Indexing vs. Safe Staged Force Re-Indexing
- **Normal Indexing (`force_reindex=False`)**: Reuses the active collection and upserts records. Re-indexing identical documents is idempotent and produces no duplicates.
- **Safe Force Re-Indexing (`force_reindex=True`)**:
  1. The existing active collection is preserved throughout the process.
  2. Embeddings are populated into a temporary staging collection generated via `generate_temporary_collection_name(base, tag, purpose="tmp")`. The name is guaranteed to stay $\le 63$ characters even if the target name is already 63 characters.
  3. The temporary collection is validated for expected record count, embedding dimensions, and cosine distance metric.
  4. Only after successful validation is the temporary collection promoted to active:
     - The existing collection is renamed to a bounded temporary backup (`generate_temporary_collection_name(..., purpose="bak")`).
     - The temporary collection is renamed to the active collection name.
     - The temporary backup is deleted. If backup cleanup encounters an OS/file-lock error, the promotion remains fully valid and a clear warning is logged.
     - If promotion itself encounters an unexpected error, rollback restores the backup collection.
  5. If embedding generation, batch upsert, or validation fails at any point prior to promotion, the temporary collection is cleaned up immediately and the existing active collection remains completely untouched.
  6. Collections belonging to other embedding configurations are never modified.

> [!NOTE]
> **Promotion Atomicity Limitation**: ChromaDB does not support native multi-collection atomic swap transactions. Promotion is performed sequentially using safe backup renames (`col.modify(name=...)`) with automatic rollback on error. In a single-process embedded SQLite setup, this offers robust protection against data corruption.

### E. Programmatic Indexing & Collection Inspection Example
```python
from disuruhsuruh_rag.indexing.pipeline import index_knowledge_base
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider

# Run indexing
result = index_knowledge_base(force_reindex=False, batch_size=16)
print(f"Collection: {result.collection_name}, Indexed Records: {result.indexed_records_count}")

# Inspect collection info
store = ChromaVectorStore()
provider = create_embedding_provider()
collection = store.get_or_create_collection(provider)
info = store.get_collection_info(collection)
print(f"Record count: {info.record_count}, Distance Metric: {info.distance_metric}")
```

### F. Semantic Retrieval Example
The `RetrievalEngine` performs semantic similarity search against the active ChromaDB collection without invoking any LLM generation:
```python
from disuruhsuruh_rag.retrieval.engine import RetrievalEngine

engine = RetrievalEngine()
response = engine.retrieve("Bagaimana cara memesan kurir?", top_k=3)

print(f"Queried Collection: {response.collection_name}")
for doc in response.documents:
    print(f"Rank {doc.rank} | Sim: {doc.similarity:.4f} | Dist: {doc.cosine_distance:.4f} | {doc.id}")
    print(f"{doc.text}\n")
```

---

## 6. Setup and Installation

### A. Prerequisites
- Python 3.10 or later installed on your system.

### B. Create and Activate Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### C. Install Dependencies

Install the core dependencies:
```bash
pip install -r requirements.txt
```

To install editable package mode along with development dependencies:
```bash
pip install -e ".[dev]"
```

### D. Configure Environment Variables

1. Copy the template `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and configure settings or provider keys as needed.

---

## 7. Running Tests

### A. Run Automated Unit & Regression Tests (Mocked API calls)
```bash
pytest
```

To run vector store and indexing tests specifically:
```bash
pytest tests/test_vector_store.py tests/test_indexing.py
```

### B. Run Optional Live Embedding Integration Tests
To verify live calls against actual provider APIs using credentials in your `.env`:
```powershell
$env:RUN_LIVE_EMBEDDING_TESTS="1"; pytest -k "test_live_gemini_embedding"
```

---

## 8. LLM Provider Integration (Part 7)

### Overview
A modular, provider-independent LLM integration subsystem supporting Google Gemini, Groq, and OpenAI. It maintains clear separation between text generation (LLMs) and vector conversion (Embeddings), allowing seamless switching between LLM vendors via configuration without touching business logic or future RAG pipelines.

### Supported Providers
1. **Google Gemini**: Uses official `google-genai` SDK (`gemini-3.8-flash`). Maps `system_instruction`, `temperature`, and `max_output_tokens`.
2. **Groq**: Uses official `groq` SDK (`openai/gpt-oss-120b`). High-speed inference using open-source architectures.
3. **OpenAI**: Uses official `openai` SDK (`gpt-4o-mini`). Industry standard chat completion API.

### Key Architecture Components
- **`BaseLLMProvider` Protocol & `AbstractLLMProvider` ABC**: Unified interface (`generate_response`, `provider_name`, `model_name`, `get_info`) with input validation, temperature range checks `[0.0, 2.0]`, and positive token constraints.
- **`LLMResponse` Data Model**: Structured output containing generated `text`, `provider_name`, `model_name`, `duration_seconds`, optional token usage (`input_tokens`, `output_tokens`, `total_tokens`), and `finish_reason`.
- **`create_llm_provider` Factory**: Centralized factory respecting active `Settings`, performing lazy imports to prevent loading unused SDKs, validating API keys, and raising structured project exceptions.
- **Exception Hierarchy**: Granular error handling (`LLMAuthenticationError`, `LLMRateLimitError`, `LLMNetworkError`, `LLMInvalidParametersError`, `LLMEmptyResponseError`, `LLMProviderError`) with automatic secret sanitization preventing API keys from leaking into logs or exception traces.

---

## 9. RAG Pipeline & Grounded Response (Part 8)

### Overview
Integrates the Retrieval Engine (Part 6) and the LLM Provider subsystem (Part 7) into a unified end-to-end question-answering pipeline. The pipeline enforces strict factual grounding, ensuring that the chatbot answers customer inquiries using only retrieved FAQ documents while preventing hallucinated pricing, policies, or coverage areas.

### Key Architecture Components
- **`RAGPipeline` Central Orchestrator**: Manages query validation, retrieval execution, boundary-preserving context generation, grounded prompt assembly, LLM invocation, duration tracking, and response status detection. Supports full dependency injection of `RetrievalEngine` and `BaseLLMProvider`.
- **`RAGResponse` & `SourceReference` Models**: Structured response models containing the generated answer, execution status (`answered` vs `insufficient_context`), attributed sources with similarity/distance metrics and FAQ categories, token consumption metrics, and duration diagnostics.
- **Context Construction (`build_context`)**: Converts retrieved documents into cleanly demarcated blocks, retaining FAQ IDs, categories, questions, and answers without leaking internal vector artifacts or distances.
- **Grounded Prompt Construction (`build_grounded_prompt`, `build_system_instruction`)**: Enforces strict grounding rules, defense against prompt injection (treating retrieved documents and query as untrusted reference data), Indonesian natural language formatting, and polite redirection to UMKM administration when knowledge is missing.
- **Insufficient Context Handling (`detect_response_status`)**: Detects when retrieved context is empty or when the model explicitly identifies missing information, classifying the outcome as `ResponseStatus.INSUFFICIENT_CONTEXT` while preserving retrieved source references.
- **RAG Exception Hierarchy**: Granular error handling (`RAGInvalidQueryError`, `RAGRetrievalError`, `RAGPromptError`, `RAGGenerationError`, `RAGEmptyResponseError`) with automatic API credential sanitization.

### Part 8.1 Reliability Hardening
- **Similarity Threshold Unset by Default**: `retrieval_similarity_threshold` defaults to `None`. No implicit similarity filtering is applied unless an explicit numeric threshold is configured, reserving calibration for Part 10.
- **Zero-Document Short-Circuit**: If retrieval returns 0 documents or if an explicit threshold filters out all records, the pipeline short-circuits without invoking the LLM provider, saving latency/cost and immediately returning a polite `insufficient_context` response.
- **Explicit Response Status Protocol**: Grounded prompts enforce a structured `STATUS: [ANSWERED]` or `STATUS: [INSUFFICIENT_CONTEXT]` header. The orchestrator validates this status and cleanly strips it so internal tags are never visible in customer-facing answers. A conservative heuristic fallback protects against malformed markers.
- **Partial Answer Support**: Supports answering documented service details while explicitly noting unsupported elements (e.g. unlisted pricing) under `STATUS: [ANSWERED]` with preserved sources.

---

## 10. Command-Line Interface (CLI) (Part 9)

### Overview
A clean terminal interface for the Disuruhsuruh RAG chatbot. The CLI is strictly an interaction layer delegating all retrieval, grounding, and response generation to `RAGPipeline`. It provides both an interactive terminal chat session and a one-shot query execution mode, with built-in Indonesian formatting, error masking, and graceful recovery.

### Usage Guide (Windows PowerShell)

#### 1. Configure Providers in `.env`
Ensure your `.env` contains valid credentials for the selected embedding and LLM providers:
```ini
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=AIzaSy...

LLM_PROVIDER=gemini
GEMINI_LLM_MODEL=gemini-3.8-flash
```

#### 2. Index the Knowledge Base
Indexing is an explicit operation and is **never** run automatically during chat startup. By default, the pipeline loads FAQ JSON (`KNOWLEDGE_BASE_FORMAT=faq`, `KNOWLEDGE_BASE_PATH=./data/knowledge_base/faq.json`):
```powershell
python -m disuruhsuruh_rag.cli --index
```
To force rebuild the index safely:
```powershell
python -m disuruhsuruh_rag.cli --force-reindex
```
To index a structured `KnowledgeDocument` JSON file instead of the default FAQ format, pass `--kb-format document` (and optionally `--kb-path`, or set `KNOWLEDGE_BASE_FORMAT=document` and `KNOWLEDGE_BASE_PATH`):
```powershell
python -m disuruhsuruh_rag.cli --force-reindex --kb-format document --kb-path ./data/knowledge_base/business_kb.json
```
- **Replacing an existing FAQ collection:** Always use `--force-reindex` when switching from the experimental FAQ dataset (`FAQ*` IDs) to a new document collection, because `--index` only upserts by ID and will not remove stale records with different IDs.
- **Note on future scopes:** Website KB ingestion and retrieval-time `domain` metadata filtering are **not** implemented yet.

#### 3. Interactive Chat Mode
Start the interactive conversational session:
```powershell
python -m disuruhsuruh_rag.cli
```
With source references enabled by default:
```powershell
python -m disuruhsuruh_rag.cli --show-sources
```
Interactive commands:
- `/exit` or `/quit`: Terminate the chat session cleanly.
- `/sources`: Toggle display of FAQ source references (ID, category, similarity score, rank).
- `/help`: Display in-session command instructions.

#### 4. One-Shot Query Mode
Submit a single question and receive an immediate answer:
```powershell
python -m disuruhsuruh_rag.cli "Apa saja layanan yang disediakan Disuruhsuruh?"
```
Or with source attribution:
```powershell
python -m disuruhsuruh_rag.cli "Berapa tarif layanan bersih rumah?" --show-sources
```

### Error Handling & Safeguards
- **Missing Collection**: If the ChromaDB collection has not been indexed, the CLI alerts the user in Indonesian with instructions to run `--index` and exits cleanly (code 1) without a raw traceback.
- **Missing API Keys**: Alerts the user about missing environment variables without exposing sensitive credentials.
- **Recoverable Interactive Errors**: If an individual question fails (e.g. network timeout or API rate limit), the error is explained in Indonesian and the session remains open for subsequent queries.
- **Graceful Termination**: `Ctrl+C` and `Ctrl+D` (`EOF`) exit cleanly with an exit code of 0.

---

## 11. Standalone REST API (FastAPI v1)

The project includes a standalone FastAPI v1 wrapper (`disuruhsuruh_rag.api.main:app`) around the shared RAG service layer (`disuruhsuruh_rag.service`).

### A. Prerequisites
- **Python**: `>=3.10` (declared in `pyproject.toml`).
- **Create and activate a virtual environment**:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **Install the package** from its declared metadata:
  ```powershell
  pip install .
  ```
  - Development/test tools (`pytest`, `httpx`):
    ```powershell
    pip install ".[dev]"
    ```
  - Optional local CPU embeddings (`bge_m3` via `sentence-transformers` and `torch`):
    ```powershell
    pip install ".[local-embeddings]"
    ```

### B. Environment Configuration
Create a local `.env` from `.env.example` (never commit `.env`):
```powershell
Copy-Item .env.example .env
```

Configure the required variables in `.env` (or process environment):
- **Provider selection & credentials**: `EMBEDDING_PROVIDER` (`gemini`, `openai`, or `bge_m3`), `LLM_PROVIDER` (`gemini`, `groq`, or `openai`), and the corresponding provider key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`).
- **API Bearer authentication**: `API_BEARER_TOKEN` — must be a strong random secret used only for HTTP API authentication (`POST /chat`), completely separate from CLI settings and provider API keys. If missing or empty, `/ready` reports `not_ready` (`503`) and `/chat` fails closed (`401`).
- **Storage & data paths**: `CHROMA_PERSIST_DIRECTORY` (default `./data/chromadb`) and `KNOWLEDGE_BASE_PATH` (default `./data/knowledge_base/faq.json`).
- **Logging**: `LOG_LEVEL` (default `INFO`, e.g., `DEBUG`, `INFO`, `WARNING`).

### C. Knowledge Base Preparation
Knowledge-base preparation, indexing, and API serving are strictly separated:
1. **Prepare the FAQ file** at `KNOWLEDGE_BASE_PATH`.
   > **Note:** The current `data/knowledge_base/faq.json` contains **9 experimental temporary FAQs** that have **not** been approved by the UMKM owner for production use.
2. **Run explicit indexing** before starting the API (API startup checks the collection with `check_collection=True` and **never** performs automatic indexing):
   ```powershell
   python -m disuruhsuruh_rag.cli --index
   ```
   To safely rebuild an existing collection:
   ```powershell
   python -m disuruhsuruh_rag.cli --force-reindex
   ```
3. Ensure the persisted `CHROMA_PERSIST_DIRECTORY` is preserved and accessible to the API process so `/ready` can report `ready` (`200`).

### D. API Startup
Start the API using a single Uvicorn worker (MVP baseline):
```powershell
uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```
- **Working-directory assumption**: If the package is installed non-editably (`pip install .`) into `site-packages`, `get_project_root()` falls back to the current working directory (`Path.cwd()`). Run Uvicorn from the repository/app root containing `.env` and `data/`, or supply environment variables and absolute `CHROMA_PERSIST_DIRECTORY` / `KNOWLEDGE_BASE_PATH` paths explicitly.
- If pipeline initialization or `API_BEARER_TOKEN` validation fails at startup, the HTTP server stays alive so `GET /health` continues returning `200`, while `GET /ready` and `POST /chat` report unavailability (`503` / `401`).

### E. API Verification
1. **Liveness (`GET /health`)** — returns HTTP `200` `{"status": "ok"}` while the process is alive:
   ```bash
   curl -s http://127.0.0.1:8000/health
   ```
2. **Readiness (`GET /ready`)** — returns HTTP `200` `{"status": "ready"}` when initialized, or HTTP `503` `{"status": "not_ready"}` during startup or after initialization failure:
   ```bash
   curl -s http://127.0.0.1:8000/ready
   ```
3. **Chat (`POST /chat`)** — requires `Authorization: Bearer <API_BEARER_TOKEN>`, accepts `{"query": "..."}` only (trimmed, 1–1,000 characters, extra fields rejected with `422`), and returns `{"query", "answer", "status", "sources"}` where each source exposes only `category`, `rank`, and `similarity`:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/chat \
     -H "Authorization: Bearer your_api_bearer_token_here" \
     -H "Content-Type: application/json" \
     -d '{"query": "Apa saja layanan yang tersedia di DISURUHSURUH?"}'
   ```
   - Missing/invalid Bearer token returns HTTP `401` with `WWW-Authenticate: Bearer`.
   - Uninitialized/failed pipeline returns HTTP `503`.
   - Upstream provider failures return sanitized HTTP `502`; unexpected internal errors return sanitized HTTP `500`.

### F. Vector Store Selection (ChromaDB & Qdrant)
The application supports both local ChromaDB and remote Qdrant via `VECTOR_STORE_PROVIDER` (`create_vector_store`):
- **Local development with ChromaDB (default)**:
  - Set `VECTOR_STORE_PROVIDER=chroma` (default) and `CHROMA_PERSIST_DIRECTORY=./data/chromadb`.
  - Index locally with `python -m disuruhsuruh_rag.cli --index`.
- **Remote Qdrant / Qdrant Cloud**:
  - Set `VECTOR_STORE_PROVIDER=qdrant`, `QDRANT_URL=<your-qdrant-url>`, `QDRANT_API_KEY=<your-qdrant-api-key>`, and optionally `QDRANT_COLLECTION_ALIAS` (defaults to `disuruhsuruh_active`).
  - **Logical Alias vs. Versioned Physical Collections:** `QdrantVectorStore` separates the stable logical alias (`disuruhsuruh_active`) used by runtime retrieval and `--index` from versioned physical collections created during `--force-reindex`. Never create a physical collection with the same name as `QDRANT_COLLECTION_ALIAS`.
  - **Initial Indexing & Safe Rebuilds (`--force-reindex`):**
    - Run `--force-reindex` when creating the alias for the first time or when rebuilding with a new dataset:
      ```powershell
      python -m disuruhsuruh_rag.cli --force-reindex --kb-format document --kb-path ./data/knowledge_base/business_kb.json --kb-path ./data/knowledge_base/website_kb.json
      ```
    - `prepare_rebuild_collection()` builds a new versioned physical collection, validates count/dimensions/cosine metric, and atomically creates or switches `QDRANT_COLLECTION_ALIAS` (`[DeleteAliasOperation, CreateAliasOperation]`).
    - **Retention & Rollback:** Previous physical collections are **retained** after promotion for instant rollback via alias switching; deleting unused old physical collections is an explicit manual operation separate from promotion.
    - **Runtime Verification:** API startup resolves `QDRANT_COLLECTION_ALIAS` via `get_aliases()`, confirms the physical target exists in `get_collections()`, checks dimensions and cosine distance, and verifies `count > 0` without mutating or auto-indexing. *(Note: Live Qdrant migration of the deployed Render service is a separate deployment step and has not been executed automatically.)*
  - Remote Qdrant Cloud was added to support hosted API deployment without relying on ephemeral container disks, and is now active on the public Render Free deployment (`https://disuruhsuruh-rag-api.onrender.com`, manually verified on `2026-12-09`; see [Section 12](#12-render-free-deployment-prototype--demo) and [docs/DEPLOYMENT_CHECKPOINT.md](./docs/DEPLOYMENT_CHECKPOINT.md)). Website backend integration and end-to-end acceptance testing remain pending/in progress.

---

## 12. Render Free Deployment (Prototype / Demo)

The repository includes a Render Blueprint ([render.yaml](./render.yaml)) and Python version pin ([.python-version](./.python-version)) for deploying the standalone FastAPI service (`disuruhsuruh-rag-api`, Blueprint `disuruhsuruh-rag-blueprint`) on **Render Free** backed by **Qdrant Cloud Free** as the remote vector store.

- **Deployed Public API Base URL:** `https://disuruhsuruh-rag-api.onrender.com`
- **Public Swagger UI:** `https://disuruhsuruh-rag-api.onrender.com/docs`
- **Public OpenAPI Schema:** `https://disuruhsuruh-rag-api.onrender.com/openapi.json`
- **Deployment Checkpoint:** Manually verified on `2026-12-09` (see [docs/DEPLOYMENT_CHECKPOINT.md](./docs/DEPLOYMENT_CHECKPOINT.md)).

> **Scope & Knowledge Base Status:** This deployment is for **academic prototype/demo scope only** and must not be treated as highly available or production-hardened (not load-tested or stress-tested). The current Qdrant collection holds **9 experimental/temporary FAQ entries** that have **not** all been officially approved by the business owner; unverified/disputed details include operating hours, *Antar Barang* pricing examples, *Titip Beli* additional fees, *Bersih-Bersih* pricing, and cancellation fee/policy.

### Blueprint & Runtime Summary
- **Independent Service Boundary:** The FastAPI service is deployed separately from the website backend (Node.js/Express) and must not be merged into it. The website backend calls the RAG API over HTTPS with `API_BEARER_TOKEN` kept strictly server-side (never exposed to browser/frontend code).
- **Python Version Pin**: `.python-version` pins `3.13.5`.
- **Build Command**: `pip install .` — installs the Python package and its runtime dependencies only. Knowledge-base indexing is **not** run during build or application startup; the deployed API uses the existing Qdrant Cloud collection.
- **Start Command**: `uvicorn disuruhsuruh_rag.api.main:app --host 0.0.0.0 --port $PORT --workers 1` — runs a single Uvicorn worker bound to Render's `$PORT`.
- **Health Check Path**: `/ready` — returns HTTP `200` (`{"status": "ready"}`) only when `API_BEARER_TOKEN` is configured, Qdrant Cloud is reachable, and the target collection passes validation (`check_collection=True`); returns HTTP `503` otherwise.

### Environment Variables & Secrets
- **Non-secret variables** (defined in `render.yaml`):
  - `ENVIRONMENT=production`
  - `LOG_LEVEL=INFO`
  - `VECTOR_STORE_PROVIDER=qdrant`
  - `EMBEDDING_PROVIDER=gemini`
  - `LLM_PROVIDER=groq`
- **Required secrets** (declared with `sync: false` in `render.yaml`; configured manually in the Render Dashboard and never committed to Git):
  - `QDRANT_URL`
  - `QDRANT_API_KEY`
  - `API_BEARER_TOKEN`
  - `GEMINI_API_KEY`
  - `GROQ_API_KEY`

Generate a strong random `API_BEARER_TOKEN` locally before configuring Render:
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### Render Free & Qdrant Free Limitations
- **Idle spin-down & cold start**: Render Free web services may spin down after inactivity; the first request after inactivity may experience a cold start taking **50 seconds or longer**.
- **Qdrant Cloud Free limits**: Subject to Qdrant Cloud Free tier inactivity and resource limitations.
- **Ephemeral filesystem**: Render Free has no persistent disk; vector data persists remotely in Qdrant Cloud rather than on the Render container filesystem.

### Website Integration Status
- **API deployment:** COMPLETED (`https://disuruhsuruh-rag-api.onrender.com`)
- **API handover:** COMPLETED (Base URL, endpoint contract, request/response examples, Node.js integration example, Swagger/OpenAPI URLs, and private-channel Bearer token shared)
- **Website integration:** PENDING / IN PROGRESS
- **Website end-to-end acceptance testing:** NOT STARTED

### Verifying the Deployed Service
Replace `<YOUR_API_BEARER_TOKEN>` with your configured token:
```bash
curl -s https://disuruhsuruh-rag-api.onrender.com/health
curl -s https://disuruhsuruh-rag-api.onrender.com/ready
curl -s -X POST https://disuruhsuruh-rag-api.onrender.com/chat \
  -H "Authorization: Bearer <YOUR_API_BEARER_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"query": "Apa saja layanan yang tersedia di DISURUHSURUH?"}'
```




