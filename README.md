# AI Sales Assistant

An AI-powered knowledge and sales assistance platform designed to help users understand Dubai business formation, licensing, regulatory requirements, documentation and business setup services.

The project aims to transform information from business setup websites into a structured, searchable and continuously maintainable knowledge base. This knowledge will eventually power an intelligent sales assistant capable of understanding customer requirements, identifying suitable business setup services and guiding customers through the necessary prerequisites.

**Current development stage:** Offline Website Ingestion Pipeline

---

## 1. Project Overview

Dubai has multiple business jurisdictions, licensing authorities, free zones and regulatory requirements. Understanding the correct business setup process often requires navigating large amounts of information distributed across websites, service pages and documents.

This project aims to address that problem by developing an AI-powered assistant that can:

- Collect and process information from approved business setup websites.
- Extract services, requirements, eligibility conditions and supporting information.
- Convert unstructured website content into structured knowledge.
- Use semantic search and retrieval-augmented generation (RAG) to retrieve relevant information.
- Identify the questions required to understand a customer's business requirements.
- Guide customers through the business setup process.
- Maintain an admin-controlled knowledge approval workflow.

The system is being developed using a modular architecture, separating data ingestion, knowledge processing, AI orchestration, APIs and administrative interfaces.

## 2. Project Objectives

The primary objectives are:

1. **Automated Knowledge Collection:** Crawl approved websites and collect relevant HTML pages and linked documents.
2. **Structured Information Extraction:** Extract meaningful content while preserving headings, paragraphs, lists, tables and source references.
3. **Knowledge Versioning:** Detect content changes and maintain historical versions of documents.
4. **Semantic Knowledge Retrieval:** Generate vector embeddings and store them for semantic search.
5. **AI-Based Knowledge Discovery:** Identify services, prerequisites, regulatory conditions, documentation requirements and customer-answerable questions.
6. **Human-in-the-Loop Validation:** Require administrator approval before discovered knowledge becomes available to the assistant.
7. **Intelligent Customer Assistance:** Eventually use approved knowledge to answer customer questions and guide business setup decisions.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.13 |
| Backend API | FastAPI |
| Administrative interface | Streamlit |
| Web scraping | HTTPX, BeautifulSoup |
| Browser automation (when required) | Playwright |
| Database | PostgreSQL 16 |
| Vector database | pgvector |
| ORM | SQLAlchemy 2.x |
| Database migrations | Alembic |
| Cache and session storage | Redis |
| Background processing | Celery |
| Task scheduling | Celery Beat |
| LLM provider | Groq |
| AI orchestration | LangGraph |
| Embedding models | Hugging Face / Sentence Transformers |
| Testing | Pytest |
| Containerization | Docker Compose |

## 4. System Architecture

The application follows a modular monolith architecture with clearly separated responsibilities.

### High-level architecture

```text
                 APPROVED WEBSITE
                        |
                        v
                WEBSITE CRAWLER
                        |
             +----------+----------+
             |                     |
             v                     v
         HTML PAGES           LINKED PDFs
             |                     |
             v                     v
           CONTENT EXTRACTION
                        |
                        v
              NORMALIZATION
                        |
                        v
              CONTENT HASHING
                        |
                        v
              VERSION MANAGEMENT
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
                 PGVECTOR
                        |
                        v
             AI KNOWLEDGE DISCOVERY
                  (Groq + LangGraph)
                        |
                        v
              KNOWLEDGE PROPOSALS
                        |
                        v
                ADMIN APPROVAL
                        |
                        v
              APPROVED KNOWLEDGE
                        |
                        v
             FUTURE CUSTOMER ASSISTANT
```

### Architectural principles

- Separation of concerns.
- Centralized application configuration.
- Environment-based credential management.
- Dependency injection.
- Modular infrastructure and service layers.
- Provider adapters to support future changes in LLM and embedding providers.
- Independent testing of individual components.
- Version-controlled knowledge with explicit approval states.

## 5. Current Implementation

The initial development milestone focuses on building a reliable offline website ingestion pipeline.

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
- Request timeout and crawl delay.

The crawler starts from a single approved seed URL and discovers additional pages within the approved hostname.

The website root and crawler seed URL are maintained separately.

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

- Normalizes Unicode characters.
- Standardizes whitespace and line endings.
- Preserves extracted content structure.
- Normalizes tables, lists and headings.
- Generates deterministic serialized content.

This provides consistent content for hashing, versioning and future chunking.

### 5.4 Content hashing and change detection

SHA-256 hashing is used to identify changes in normalized document content.

The system compares the newly extracted content hash against the latest stored document version.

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
- Document chunks.

This separation allows the same website page to have multiple historical content versions without overwriting previously stored information.

### 5.6 Database infrastructure

PostgreSQL 16 and pgvector are configured using Docker Compose.

Redis is also configured for future caching, session management and background task processing.

SQLAlchemy provides asynchronous database operations, while Alembic manages schema migrations.

---

## 6. Database Structure

The initial database schema contains 15 tables:

| Table | Responsibility |
|---|---|
| `website_sources` | Approved website source configuration |
| `website_pages` | Discovered website pages and crawl status |
| `documents` | Logical document records |
| `document_versions` | Historical document content versions |
| `document_chunks` | Chunked document content and embeddings |
| `services` | Discovered business setup services |
| `service_versions` | Historical service versions |
| `service_requirements` | Prerequisites and requirements |
| `service_questions` | Customer-answerable questions |
| `question_requirement_links` | Relationships between questions and requirements |
| `discovery_runs` | AI knowledge discovery execution records |
| `discovery_candidates` | Proposed knowledge discoveries |
| `candidate_evidence` | Supporting document evidence |
| `knowledge_reviews` | Administrator review and approval records |
| `alembic_version` | Database migration tracking |

The `document_chunks` table uses a 384-dimensional vector column, compatible with the configured `sentence-transformers/all-MiniLM-L6-v2` embedding model.

A vector HNSW index is configured for cosine similarity searches.

**Note:** The database schema is established, but chunk generation and embedding storage are not yet implemented in the current ingestion pipeline.

---

## 7. Project Structure

```text
dubai-ai-sales-assistant/
│
├── alembic/
│   ├── versions/
│   ├── env.py
│   └── script.py.mako
│
├── apps/
│   ├── api/
│   │   └── main.py
│   │
│   ├── streamlit/
│   │   └── app.py
│   │
│   └── worker/
│       └── celery_app.py
│
├── config/
│   └── settings.py
│
├── scripts/
│   ├── run_crawler.py
│   └── run_ingestion.py
│
├── src/
│   └── sales_assistant/
│       │
│       ├── core/
│       │   └── config.py
│       │
│       ├── infrastructure/
│       │   ├── database/
│       │   │   ├── models/
│       │   │   ├── base.py
│       │   │   └── session.py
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
│               ├── hashing.py
│               ├── normalizer.py
│               ├── pipeline.py
│               ├── service.py
│               └── versioning.py
│
├── tests/
│   ├── infrastructure/
│   │   └── scraping/
│   ├── integration/
│   └── modules/
│       └── ingestion/
│
├── .env.example
├── .gitignore
├── alembic.ini
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 8. Installation and Setup

### Prerequisites

Install the following:

- Python 3.13
- Git
- Docker Desktop
- PostgreSQL client tools (optional, for direct `psql` access)

### Step 1: Clone the repository

```bash
git clone https://github.com/abeecodes/ai_sales_assistant.git

cd ai_sales_assistant
```

### Step 2: Create a virtual environment

Windows PowerShell:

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

Update the configuration values in `.env`.

Important settings include:

```env
APP_ENV=development
DEBUG=false

POSTGRES_HOST=localhost
POSTGRES_PORT=5433
POSTGRES_DB=dubai_sales_assistant
POSTGRES_USER=app_user
POSTGRES_PASSWORD=your_local_password

REDIS_URL=redis://localhost:6379/0

GROQ_API_KEY=your_groq_api_key

LLM_PROVIDER=groq

EMBEDDING_PROVIDER=huggingface
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSIONS=384

SOURCE_WEBSITE_URL=https://www.inzone.ae/product/dubai-mainland-company-formation/
SCRAPER_MAX_PAGES=100
SCRAPER_DELAY_SECONDS=1.0
```

Use the actual PostgreSQL host port from your Docker Compose configuration. The example above assumes the host port is 5433.

Database connection URLs are constructed centrally from the PostgreSQL settings.

**Never commit `.env` or actual credentials to GitHub.**

### Step 5: Start infrastructure

```powershell
docker compose up -d
```

Check container status:

```powershell
docker compose ps
```

PostgreSQL and Redis should both report healthy/running.

### Step 6: Run database migrations

```powershell
alembic upgrade head
```

This creates the application database schema.

---

## 9. Running the Ingestion Pipeline

The ingestion pipeline can be executed using:

```powershell
python scripts/run_ingestion.py
```

The pipeline performs the following operations:

1. Crawls the configured website.
2. Discovers internal pages.
3. Registers the website source.
4. Registers or retrieves individual page records.
5. Extracts HTML content.
6. Normalizes the extracted content.
7. Calculates SHA-256 hashes.
8. Checks for existing document versions.
9. Creates new versions only when content changes.
10. Records crawl and ingestion results.

A separate crawler-only script is also available:

```powershell
python scripts/run_crawler.py
```

---

## 10. Running Tests

Execute the test suite using:

```powershell
pytest
```

Run with verbose output:

```powershell
pytest -v
```

Run a specific test module:

```powershell
pytest tests/modules/ingestion/
```

The test database is configured separately from the application database to prevent accidental modification of application data during testing.

---

## 11. Development Roadmap

The project is being developed in incremental milestones.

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
- [x] Automated tests.
- [x] Live website ingestion validation.
- [x] Unchanged-content detection.

### Milestone 2 — Chunking and vector embeddings

**Status: Planned**

- [ ] Implement document chunking.
- [ ] Preserve heading and section context.
- [ ] Configure chunk size and overlap.
- [ ] Generate Hugging Face embeddings.
- [ ] Store embeddings in pgvector.
- [ ] Implement semantic similarity search.
- [ ] Associate chunks with their document versions and source evidence.

### Milestone 3 — AI knowledge discovery

**Status: Planned**

- [ ] Integrate Groq.
- [ ] Implement LangGraph discovery workflows.
- [ ] Identify business setup services.
- [ ] Extract prerequisites and eligibility conditions.
- [ ] Identify regulatory and documentation requirements.
- [ ] Generate customer-answerable questions.
- [ ] Attach supporting source evidence.
- [ ] Detect duplicates and contradictory information.

### Milestone 4 — Knowledge validation and approval

**Status: Planned**

- [ ] Build knowledge proposal workflows.
- [ ] Implement administrator review interfaces.
- [ ] Approve or reject discovered information.
- [ ] Maintain historical approved versions.
- [ ] Prevent unapproved knowledge from entering the published knowledge base.

### Milestone 5 — Customer-facing AI assistant

**Status: Planned**

- [ ] Implement retrieval-augmented generation.
- [ ] Build conversational workflows using LangGraph.
- [ ] Identify customer requirements through dynamic questions.
- [ ] Recommend relevant business setup services.
- [ ] Generate source-grounded answers.
- [ ] Implement conversation and session management.

### Milestone 6 — Production readiness

**Status: Planned**

- [ ] Background ingestion with Celery.
- [ ] Scheduled website updates.
- [ ] Monitoring and logging.
- [ ] API authentication and authorization.
- [ ] Administrative access controls.
- [ ] Deployment and production configuration.

---

## 12. Engineering Principles

The project follows these development principles:

**Modularity:** Each major responsibility is implemented independently to simplify testing and maintenance.

**Configuration management:** Credentials, connection settings and application configuration are centralized in environment variables and the configuration module.

**Data integrity:** Document versioning ensures that previous content is preserved when website information changes.

**Source traceability:** Discovered knowledge should remain linked to the original document and supporting evidence.

**Human oversight:** AI-discovered knowledge must be reviewed before becoming available to the customer-facing assistant.

**Incremental development:** Each milestone is implemented and validated before moving to the next.

---

## 13. License and Project Information

This project is currently under active development.
