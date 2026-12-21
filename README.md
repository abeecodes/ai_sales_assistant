# Dubai Business Setup AI Sales Assistant

An AI-powered knowledge ingestion and sales assistance platform designed to help customers understand Dubai business formation, licensing, regulatory requirements, documentation and business setup services.

The project transforms information from approved business setup websites into a structured, versioned and searchable knowledge base. This knowledge will eventually power an intelligent sales assistant capable of understanding customer requirements, identifying relevant business setup services and guiding customers through the necessary prerequisites.

**Current development stage:** Website ingestion and indexing are implemented. Semantic, keyword and hybrid retrieval, retrieval evaluation, and provider-independent RAG answer generation are also implemented. Retrieval quality improvement and the customer-facing API/workflows remain in progress.

---

## 1. Project Overview

Dubai has multiple business jurisdictions, licensing authorities, free zones and regulatory requirements. Understanding the correct business setup process often requires navigating large amounts of information distributed across websites and documents.

This project aims to address that problem by developing an AI-powered assistant that can:

- Collect information from approved business setup websites.
- Extract services, requirements, eligibility conditions and supporting information.
- Convert unstructured website content into structured knowledge.
- Maintain historical versions of website information.
- Generate semantic embeddings and retrieve relevant information.
- Identify questions required to understand customer requirements.
- Guide customers through the business setup process.
- Maintain an administrator-controlled knowledge approval workflow.

The application follows a modular architecture, separating scraping, ingestion, database infrastructure, embeddings, AI workflows, APIs and administrative interfaces.

## 2. Project Objectives

1. **Automated Knowledge Collection:** Crawl approved websites and collect relevant HTML pages and linked documents.
2. **Structured Information Extraction:** Extract meaningful content while preserving headings, paragraphs, lists, tables and source references.
3. **Knowledge Versioning:** Detect content changes and maintain historical document versions.
4. **Document Chunking:** Split extracted content into manageable, context-preserving chunks.
5. **Semantic Knowledge Retrieval:** Generate vector embeddings and store them in PostgreSQL using pgvector.
6. **AI-Based Knowledge Discovery:** Identify services, prerequisites, regulatory conditions, documentation requirements and customer-answerable questions.
7. **Human-in-the-Loop Validation:** Require administrator approval before discovered knowledge becomes available to the assistant.
8. **Intelligent Customer Assistance:** Use approved knowledge to answer questions and guide customers through business setup decisions.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.13 |
| Backend API | FastAPI |
| Administrative interface | Streamlit |
| Web scraping | HTTPX, BeautifulSoup |
| Browser automation when required | Playwright |
| Database | PostgreSQL 16 |
| Vector storage | pgvector |
| ORM | SQLAlchemy 2.x |
| Database migrations | Alembic |
| Cache and message broker | Redis |
| Background processing | Celery (planned integration) |
| Task scheduling | Celery Beat (planned integration) |
| LLM provider | Provider-independent LLM interface with Groq adapter |
| AI orchestration | LangGraph (planned integration) |
| Embedding models | Hugging Face / Sentence Transformers |
| Testing | Pytest |
| Containerization | Docker Compose |

## 4. System Architecture

The application follows a modular monolith architecture with clearly separated responsibilities.

### Current ingestion and indexing architecture

```text
             APPROVED WEBSITE
                     |
                     v
              WEBSITE CRAWLER
                     |
                     v
             INTERNAL LINK DISCOVERY
                     |
                     v
              HTML CONTENT EXTRACTION
                     |
                     v
                NORMALIZATION
                     |
                     v
                CONTENT HASHING
                     |
                     v
              DOCUMENT VERSIONING
                     |
                     v
                 POSTGRESQL
                     |
                     v
              DOCUMENT CHUNKING
                     |
                     v
             EMBEDDING GENERATION
                     |
                     v
               PGVECTOR STORAGE
                     |
                     v
            INDEXED KNOWLEDGE BASE
                     |
          +----------+-----------+
          |          |           |
          v          v           v
      SEMANTIC    KEYWORD     FULL-TEXT
      RETRIEVAL   RETRIEVAL   GIN INDEX
          |          |
          +----+-----+
               v
       HYBRID RETRIEVAL (RRF)
               |
               v
        CONTEXT ASSEMBLY
               |
               v
       PROMPT CONSTRUCTION
               |
               v
       LLM PROVIDER (GROQ)
               |
               v
        GROUNDED RAG ANSWER
```

### Planned AI knowledge discovery architecture

```text
            INDEXED KNOWLEDGE BASE
                     |
                     v
             SEMANTIC RETRIEVAL
                     |
                     v
              AI KNOWLEDGE DISCOVERY
                  GROQ + LANGGRAPH
                     |
                     v
               KNOWLEDGE PROPOSALS
                     |
                     v
                ADMIN REVIEW
                     |
              +------+------+
              |             |
              v             v
           APPROVED      REJECTED
              |
              v
        APPROVED KNOWLEDGE
              |
              v
      CUSTOMER-FACING AI ASSISTANT
```

### Architectural principles

- Separation of concerns.
- Centralized application configuration.
- Environment-based credential management.
- Dependency injection.
- Modular infrastructure and service layers.
- Provider adapters for embedding and LLM integrations.
- Independent testing of components.
- Version-controlled knowledge.
- Human approval before publishing AI-discovered knowledge.
- Preservation of previously indexed content until a replacement version is successfully indexed.

## 5. Current Implementation

The first major development milestone focused on creating a reliable website ingestion and indexing pipeline.

### 5.1 Website crawling

Implemented a recursive website crawler with:

- Configurable initial seed URL.
- Internal link discovery.
- Domain validation.
- External-domain restrictions.
- URL normalization.
- Duplicate URL detection.
- HTTP response handling.
- PDF link discovery.
- Configurable maximum page count.
- Configurable request timeout and crawl delay.

The crawler starts from an approved seed URL and discovers additional pages within the approved hostname.

The current website being used for ingestion is:

`https://www.inzone.ae`

The initial seed page is:

`https://www.inzone.ae/product/dubai-mainland-company-formation/`

The crawler validates URLs and prevents navigation to unapproved external domains.

### 5.2 HTML content extraction

Implemented an HTML parser that extracts:

- Page titles.
- Headings (H1–H4).
- Paragraphs.
- Ordered and unordered lists.
- Tables, including cell structure and spans.
- Relevant hyperlinks.

The parser removes irrelevant page elements such as scripts, navigation sections, footers, forms, cookie banners and popups.

### 5.3 Content normalization

Implemented a normalization module that:

- Normalizes Unicode characters using NFKC.
- Standardizes whitespace and line endings.
- Preserves extracted content structure.
- Normalizes tables, lists and headings.
- Generates deterministic serialized content.

This provides consistent content for hashing, versioning and chunking.

### 5.4 Content hashing and change detection

SHA-256 hashing is used to identify changes in normalized document content.

The system compares newly extracted content against the latest stored document version.

- Unchanged content does not create a new version.
- Changed content creates a new document version.
- Previous versions remain available.
- Crawl status and timestamps are updated independently.

### 5.5 Document versioning

The ingestion system maintains separate records for:

- Website sources.
- Website pages.
- Documents.
- Document versions.
- Document chunk sets.
- Document chunks.

This separation allows a website page to have multiple historical content versions without overwriting previously stored information.

### 5.6 Chunking

Implemented a configurable document chunking system.

The chunker:

- Uses a Hugging Face tokenizer.
- Splits content according to token count.
- Uses paragraph-aware chunking.
- Supports configurable chunk size and overlap.
- Preserves chunk ordering.
- Enforces the configured maximum chunk size.

Current default configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 500 tokens |
| Chunk overlap | 50 tokens |
| Embedding dimensions | 384 |
| Embedding batch size | 32 |

These settings are configurable and should be adjusted based on retrieval evaluation.

### 5.7 Embedding generation

Implemented a Hugging Face embedding provider using Sentence Transformers.

Current model:

`sentence-transformers/all-MiniLM-L6-v2`

The provider:

- Loads the model lazily.
- Supports configurable CPU/device selection.
- Generates normalized embeddings.
- Processes text in batches.
- Validates embedding dimensions.
- Checks for invalid or non-finite embedding values.
- Returns vectors compatible with the configured pgvector column.

The embedding dimension is 384.

### 5.8 Vector storage

Document embeddings are stored in PostgreSQL using pgvector.

The database includes:

- A 384-dimensional vector column.
- An HNSW vector index.
- Cosine similarity indexing.
- Chunk content hashes.
- Chunk metadata.

Semantic retrieval is implemented using query embeddings and PostgreSQL pgvector cosine-similarity search. Retrieval applies active-document and indexed-version filters so stale or inactive document versions are excluded.

### 5.9 Chunk-set versioning and indexing freshness

The system distinguishes between:

- `Document.current_version_id`: The latest ingested document version.
- `Document.indexed_version_id`: The latest successfully indexed document version.

Chunk sets are associated with individual document versions and processing profiles.

Each chunk set stores:

- The document version.
- A processing profile.
- A profile hash.
- An active/inactive state.
- Its associated document chunks.

This design provides several important guarantees:

1. Reprocessing with the same profile can be skipped when the document is already indexed.
2. A changed processing profile can generate a new chunk set.
3. Failed embedding generation does not replace the previous active chunk set.
4. A stale document version cannot become active if a newer version arrives during processing.
5. Database transaction failures roll back incomplete indexing changes.

The document's indexed version pointer is updated only after successful indexing.

### 5.10 Database infrastructure

PostgreSQL 16 and pgvector are configured through Docker Compose.

Redis is also configured for future caching and background processing.

SQLAlchemy provides asynchronous database operations, while Alembic manages schema migrations.

### 5.11 Retrieval

Implemented retrieval components include:

- Semantic retrieval using the Hugging Face query embedding provider and pgvector cosine similarity.
- PostgreSQL full-text keyword retrieval using `to_tsvector`, `websearch_to_tsquery` and `ts_rank_cd`.
- A GIN index on `to_tsvector('english', content)` for full-text search.
- Hybrid retrieval that combines semantic and keyword rankings using Reciprocal Rank Fusion (RRF).
- Active chunk-set and successfully indexed document-version filters.
- Retrieval diagnostics exposing semantic candidates, keyword candidates, fused rankings and final selected chunk IDs.

The keyword repository retains the `search(query, top_k=5)` interface. Keyword retrieval quality is still being investigated; the current natural-language evaluation baseline has not yet met the desired recall. RRF and context selection are being held constant while keyword retrieval is diagnosed.

### 5.12 Context assembly

Implemented a context builder that deduplicates retrieved chunks, selects chunks within a configured character budget and groups adjacent chunks from the same document version. Context assembly is covered by retrieval tests. Its selection strategy is not currently being changed while keyword retrieval is evaluated.

### 5.13 LLM integration and RAG generation

Implemented a provider-independent LLM interface with a Groq adapter and provider factory. The generation module includes:

- A prompt builder with separate system and RAG prompt modules.
- A generation service that coordinates retrieval, context assembly and LLM completion.
- A fallback response when retrieval returns no usable context.
- Source references and retrieval/context/token metadata returned separately from the customer-facing answer.

The configured Groq model is `openai/gpt-oss-120b`. Provider credentials are loaded from the local environment configuration and must not be committed.

### 5.14 Retrieval evaluation

Implemented a deterministic retrieval evaluation module and a comparison script that runs the same evaluation cases in semantic, keyword and hybrid modes. It reports keyword coverage, source coverage, pass rate, retrieved chunk/context counts and execution time. A diagnostic runner also captures candidate rankings and context selection for hybrid retrieval.

The current evaluation dataset contains five provisional cases. Its expected keywords and source URLs still require validation against the indexed source content, so the reported scores should be treated as a diagnostic baseline rather than a definitive measure of answer quality.

## 6. Database Structure

The database contains the following principal tables and structures:

| Table | Responsibility |
|---|---|
| `website_sources` | Approved website source configuration |
| `website_pages` | Discovered pages and crawl status |
| `documents` | Logical document records and version pointers |
| `document_versions` | Historical document content |
| `document_chunk_sets` | Version-specific processing and indexing sets |
| `document_chunks` | Chunk content and vector embeddings |
| `services` | Business setup services |
| `service_versions` | Historical service versions |
| `service_requirements` | Prerequisites and requirements |
| `service_questions` | Customer-answerable questions |
| `question_requirement_links` | Relationships between questions and requirements |
| `discovery_runs` | AI knowledge discovery execution records |
| `discovery_candidates` | Proposed knowledge discoveries |
| `candidate_evidence` | Supporting document evidence |
| `knowledge_reviews` | Administrator review and approval records |
| `alembic_version` | Database migration tracking |

### Discovery and approval models

The discovery models are implemented in SQLAlchemy.

`DiscoveryRun` records the execution of a discovery process, including its status, LLM provider, model and prompt version.

`DiscoveryCandidate` stores proposed services, requirements or questions, along with confidence, validation and review statuses.

`CandidateEvidence` connects a proposed discovery to supporting document chunks.

`KnowledgeReview` records approval, rejection or change requests, including reviewer information and notes.

The database models are implemented, but the complete AI discovery and approval workflows are not yet operational.

## 7. Project Structure

```text
dubai-ai-sales-assistant/
│
├── apps/
│   ├── api/
│   │   ├── main.py
│   │   └── __init__.py
│   │
│   ├── streamlit/
│   │   ├── app.py
│   │   └── __init__.py
│   │
│   └── worker/
│       ├── celery_app.py
│       └── __init__.py
│
├── alembic/
│   ├── versions/
│   ├── env.py
│   └── script.py.mako
│
├── config/
│   └── settings.py
│
├── prompts/
│
├── scripts/
│   ├── index_missing_document.py
│   ├── run_crawler.py
│   └── run_ingestion.py
│
├── src/
│   └── sales_assistant/
│       ├── core/
│       │   └── config.py
│       │
│       ├── infrastructure/
│       │   ├── database/
│       │   │   ├── models/
│       │   │   │   ├── discovery.py
│       │   │   │   ├── knowledge.py
│       │   │   │   ├── source.py
│       │   │   │   └── __init__.py
│       │   │   ├── base.py
│       │   │   └── session.py
│       │   │
│       │   ├── embeddings/
│       │   │   └── huggingface.py
│       │   │
│       │   └── scraping/
│       │       ├── client.py
│       │       ├── crawler.py
│       │       ├── domain_validator.py
│       │       ├── html_parser.py
│       │       ├── link_discoverer.py
│       │       ├── pdf_discoverer.py
│       │       └── url_normalizer.py
│       │
│       └── modules/
│           └── ingestion/
│               ├── chunker.py
│               ├── chunking_service.py
│               ├── hashing.py
│               ├── normalizer.py
│               ├── pipeline.py
│               ├── service.py
│               └── versioning.py
│
├── tests/
│   ├── infrastructure/
│   │   ├── embeddings/
│   │   └── scraping/
│   ├── integration/
│   └── modules/
│       └── ingestion/
│
├── .env
├── .env.example
├── .gitignore
├── alembic.ini
├── crawl_test_results.json
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

### Important implementation notes

- `src/sales_assistant/core/config.py` currently contains the central Pydantic settings configuration.
- `config/settings.py` currently appears to be empty and should not be treated as a second active configuration source.
- `apps/api/main.py` currently exposes a basic FastAPI health endpoint.
- `apps/worker/celery_app.py` is a placeholder; Celery integration is pending.
- `apps/streamlit/app.py` is the Streamlit application entry point; its implementation has not yet been documented.
- `prompts/` is reserved for future LLM prompt templates.

## 8. Installation and Setup

### Prerequisites

Install:

- Python 3.13
- Git
- Docker Desktop
- PostgreSQL client tools (optional)

### Step 1: Clone the repository

```powershell
git clone https://github.com/abeecodes/ai_sales_assistant.git

cd ai_sales_assistant
```

### Step 2: Create a virtual environment

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a local `.env` file:

```powershell
Copy-Item .env.example .env
```

Configure the required values in `.env`.

Example configuration:

```env
APP_NAME="Dubai Business Setup AI Sales Assistant"
APP_ENV=development
DEBUG=true

SOURCE_WEBSITE_URL=https://www.inzone.ae/product/dubai-mainland-company-formation/

SCRAPER_USER_AGENT=DubaiBusinessSetupAssistant/0.1
SCRAPER_REQUEST_TIMEOUT_SECONDS=20
SCRAPER_MAX_PAGES=250
SCRAPER_DELAY_SECONDS=1.0

POSTGRES_HOST=localhost
POSTGRES_PORT=5433
POSTGRES_DB=dubai_sales_assistant
POSTGRES_USER=app_user
POSTGRES_PASSWORD=your_local_password

REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/1
CELERY_RESULT_BACKEND=redis://localhost:6379/2

GROQ_API_KEY=your_groq_api_key
LLM_PROVIDER=groq

EMBEDDING_PROVIDER=huggingface
EMBEDDING_DEVICE=cpu
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSIONS=384
EMBEDDING_BATCH_SIZE=32

CHUNK_SIZE=500
CHUNK_OVERLAP=50

APP_SECRET_KEY=replace_with_a_secure_random_secret
```

The example values should be checked against the actual `.env.example` and central settings before use.

Database URLs are constructed centrally from the PostgreSQL configuration.

**Never commit `.env` or real credentials to GitHub.**

### Step 5: Start infrastructure

```powershell
docker compose up -d
```

Check container status:

```powershell
docker compose ps
```

PostgreSQL and Redis should be running and healthy.

### Step 6: Run database migrations

```powershell
alembic upgrade head
```

This applies the database schema migrations.

## 9. Running the Ingestion Pipeline

Run the ingestion and indexing pipeline from the project root:

```powershell
python -m scripts.run_ingestion
```

The pipeline performs the following operations:

1. Crawls the configured website.
2. Discovers internal pages.
3. Registers the website source.
4. Registers or retrieves page records.
5. Extracts HTML content.
6. Normalizes extracted content.
7. Calculates SHA-256 hashes.
8. Checks existing document versions.
9. Creates new versions when content changes.
10. Chunks document content.
11. Generates embeddings.
12. Stores chunk sets and embeddings in PostgreSQL.
13. Updates document indexing pointers after successful processing.

A separate crawler-only script is also available:

```powershell
python -m scripts.run_crawler
```

### Indexing an existing document version

The project also contains a targeted indexing utility:

```powershell
python -m scripts.index_missing_document
```

This script is intended for processing a specific existing document version that was not indexed by the normal pipeline.

The version ID in the script must be checked before running it.

## 10. Running the API

The FastAPI application currently exposes a health endpoint.

Start the API using:

```powershell
uvicorn apps.api.main:app --reload
```

Health check:

```text
http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

Additional API endpoints and authentication are future work.

## 11. Running Tests

Run the test suite:

```powershell
pytest
```

Verbose output:

```powershell
pytest -v
```

Run ingestion module tests:

```powershell
pytest tests/modules/ingestion/ -v
```

Run integration tests:

```powershell
pytest tests/integration/ -v
```

The test database is configured separately from the application database to prevent accidental modification of application data during testing.

Six chunking-service integration scenarios have been verified:

1. Initial processing creates and activates a chunk set.
2. Repeated processing with the same profile avoids duplicate embedding generation.
3. A changed processing profile creates a new chunk set.
4. Embedding failure preserves the previous active chunk set.
5. A newer document version arriving during embedding prevents stale activation.
6. A failed database transaction rolls back incomplete indexing changes.

The full test suite should be run before declaring all project tests successful.

## 12. Current Database Verification

The latest verified database state:

| Metric | Verified result |
|---|---:|
| Total documents | 236 |
| Active documents | 236 |
| Documents with an indexed version pointer | 236 |
| Active chunk sets | 236 |
| Chunk sets without chunks | 0 |
| Total document chunks | 546 |
| Empty chunks | 0 |
| Average tokens per chunk | 359.69 |
| Maximum tokens per chunk | 500 |

The GIN full-text index `ix_document_chunks_content_fts` exists on `to_tsvector('english', content)`. An `EXPLAIN (ANALYZE, BUFFERS)` check confirmed that PostgreSQL can use a `Bitmap Index Scan` on this index for a full-text query.

The ingestion run log reported 236 discovered, 236 ingested, 140 indexed and zero indexing failures. The database verification subsequently showed 236 indexed document pointers and 236 active chunk sets. The run's `Indexed: 140` counter should therefore be understood as a run-level processing count, not the current total number of indexed documents; the exact counter semantics should be confirmed in the ingestion pipeline if needed.

## 13. Development Roadmap

### Milestone 1 — Website ingestion foundation

**Status: Completed**

- [x] PostgreSQL and Redis infrastructure.
- [x] SQLAlchemy models.
- [x] Alembic migrations.
- [x] Website crawler.
- [x] Internal-domain validation.
- [x] HTML extraction.
- [x] Content normalization.
- [x] SHA-256 content hashing.
- [x] Document version management.
- [x] Database persistence.
- [x] Live website ingestion validation.
- [x] Unchanged-content detection.

### Milestone 2 — Document chunking and vector embeddings

**Status: Implemented and integration-tested**

- [x] Implement document chunking.
- [x] Tokenizer-based chunk-size management.
- [x] Configurable chunk overlap.
- [x] Hugging Face embedding provider.
- [x] Embedding generation.
- [x] Store embeddings in pgvector.
- [x] Version-specific chunk sets.
- [x] Processing profile hashes.
- [x] Indexing freshness management.
- [x] Idempotent processing.
- [x] Failure-safe indexing transactions.
- [ ] Implement and evaluate semantic similarity search.
- [ ] Validate retrieval quality against representative business setup questions.

### Milestone 3 — Retrieval and RAG generation

**Status: Core implementation completed; retrieval quality improvement in progress**

- [x] Implement embedding generation for incoming queries.
- [x] Implement vector similarity search.
- [x] Filter out inactive and outdated document versions.
- [x] Return source documents and chunk metadata.
- [x] Implement configurable top-k retrieval.
- [x] Implement PostgreSQL full-text keyword retrieval and GIN indexing.
- [x] Implement hybrid retrieval using Reciprocal Rank Fusion.
- [x] Implement context assembly and prompt construction.
- [x] Implement provider-independent LLM integration with a Groq adapter.
- [x] Implement RAG generation with separate source-reference metadata.
- [x] Add retrieval evaluation across semantic, keyword and hybrid modes.
- [ ] Validate and improve the provisional evaluation dataset.
- [ ] Improve keyword retrieval recall and relevance.
- [ ] Re-evaluate retrieval quality after keyword-search improvements.

### Milestone 4 — AI knowledge discovery

**Status: Planned**

- [ ] Integrate Groq.
- [ ] Implement LangGraph discovery workflows.
- [ ] Identify business setup services.
- [ ] Extract prerequisites and eligibility conditions.
- [ ] Identify regulatory and documentation requirements.
- [ ] Generate customer-answerable questions.
- [ ] Attach supporting document evidence.
- [ ] Detect duplicates and contradictory information.
- [ ] Validate proposed discoveries.

### Milestone 5 — Knowledge validation and approval

**Status: Planned**

- [ ] Build knowledge proposal workflows.
- [ ] Implement administrator review interfaces.
- [ ] Approve or reject discovered information.
- [ ] Record reviewer decisions.
- [ ] Maintain historical approved versions.
- [ ] Prevent unapproved knowledge from entering the published knowledge base.

### Milestone 6 — Customer-facing AI assistant

**Status: RAG generation foundation implemented; customer-facing workflows planned**

- [x] Implement retrieval-augmented generation foundation.
- [x] Generate answers using retrieved context and a configurable LLM provider.
- [x] Keep source references separate from customer-facing answer text.
- [ ] Build conversational workflows using LangGraph.
- [ ] Identify customer requirements through dynamic questions.
- [ ] Recommend relevant business setup services.
- [ ] Implement conversation and session management.
- [ ] Implement lead qualification.
- [ ] Implement meeting-request and human-handoff workflows.

### Milestone 7 — Application infrastructure and production readiness

**Status: Partially scaffolded**

- [ ] Create FastAPI application entry point.
- [ ] Implement API health endpoint.
- [ ] Create Streamlit application entry point.
- [ ] Implement Streamlit admin dashboard.
- [ ] Configure Celery application.
- [ ] Implement background ingestion tasks.
- [ ] Configure Celery Beat scheduling.
- [ ] Add monitoring and structured logging.
- [ ] Implement API authentication and authorization.
- [ ] Implement administrative access controls.
- [ ] Configure deployment and production settings.

## 14. Engineering Principles

**Modularity:** Each major responsibility is implemented independently to simplify testing and maintenance.

**Configuration management:** Credentials, connection settings and application configuration are centralized in environment variables and the central configuration module.

**Data integrity:** Document versioning ensures previous content is preserved when website information changes.

**Indexing consistency:** A document is considered current in retrieval only when its active chunk set corresponds to its successfully indexed version.

**Source traceability:** Discovered knowledge should remain linked to original documents and supporting evidence.

**Human oversight:** AI-discovered knowledge must be reviewed before becoming available to the customer-facing assistant.

**Incremental development:** Each milestone is implemented and validated before moving to the next.

## 15. Project Status

The project has progressed beyond basic web scraping.

The current system can:

- Crawl the approved website and extract and normalize website content.
- Detect content changes and maintain historical document versions.
- Split documents into token-aware chunks and generate Hugging Face embeddings.
- Store embeddings in pgvector and maintain version-specific chunk sets.
- Retrieve content using semantic similarity and PostgreSQL full-text keyword search.
- Combine semantic and keyword rankings using Reciprocal Rank Fusion.
- Assemble retrieved context and generate RAG answers through a provider-independent LLM interface with a Groq adapter.
- Return source references and retrieval metadata separately from the generated answer.
- Evaluate semantic, keyword and hybrid retrieval using a provisional test dataset.
- Prevent stale or incomplete indexing from replacing valid indexed knowledge.

The latest database verification found 236 active documents, 236 indexed-version pointers, 236 active chunk sets and 546 non-empty chunks. The PostgreSQL GIN full-text index was also verified as usable by the query planner.

The next major engineering objective is **improving and validating retrieval quality**, particularly keyword recall and the evaluation dataset. The AI knowledge discovery, administrator approval, customer-facing API, conversation management and lead-qualification workflows will build on the existing RAG foundation.

---

**Project status:** Active development  
**Python version:** 3.13  
**Database:** PostgreSQL 16 with pgvector