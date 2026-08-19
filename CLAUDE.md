# FastAPI RAG Agent — Claude Code Instructions

> **Status note**: this file records the original phased build plan (Phases 1-8
> below), and the project has since grown past it into a genuinely agentic system
> (iterative agent loop, hybrid retrieval, citation validation, streaming - see
> `README.md` §1 "Architecture" for the current design). Kept as-is for historical
> context rather than rewritten, since the phased approach and architecture rules
> below are still accurate guidance for how this codebase is organized and extended.

## Project Overview

Build a local-first RAG (Retrieval-Augmented Generation) agent inspired by the architecture of the reference repository:

https://github.com/NISARGAMIN28/fastapi-rag-agent

The goal is to reproduce the core functionality while keeping infrastructure free/local wherever possible.

The application will:

1. Scrape FastAPI documentation from a sitemap.
2. Clean and chunk the documentation.
3. Generate embeddings locally using Ollama.
4. Store embeddings and documents locally using ChromaDB.
5. Retrieve the most relevant chunks for a user question.
6. Send the retrieved context to a local LLM (via Ollama).
7. Generate an answer grounded in the retrieved documentation.
8. Return citations/source URLs.
9. Expose the RAG system through a FastAPI API.
10. Eventually expose the same functionality through MCP tools.
11. Include a basic evaluation system for retrieval quality.

---

## Core Architecture

```text
                         INGESTION
                            │
                            ▼
                     FastAPI Sitemap
                            │
                            ▼
                         Scraper
                            │
                            ▼
                         Chunker
                            │
                            ▼
                Ollama Embedding Model
                       LOCAL / FREE
                            │
                            ▼
                        ChromaDB
                       LOCAL / FREE
                            │
                            │
                            ▼
                          QUERY
                            │
                     User Question
                            │
                            ▼
                   Ollama Embedding
                            │
                            ▼
                    ChromaDB Search
                            │
                            ▼
                      Top-K Chunks
                            │
                            ▼
                     Ollama LLM (chat)
                       LOCAL / FREE
                            │
                            ▼
                    Answer + Citations
                            │
                            ▼
                      FastAPI /ask
                            │
                       ┌────┴────┐
                       │         │
                      MCP      Client
```

---

## Technology Stack

### Required

* Python 3.11+
* FastAPI
* Uvicorn
* Ollama
* `nomic-embed-text` or another suitable local embedding model
* `llama3.2` (or another suitable local chat model) for answer generation
* ChromaDB
* BeautifulSoup
* Requests
* Pydantic
* python-dotenv
* MCP Python SDK

### Explicitly avoid initially

Do NOT introduce these unless explicitly requested:

* OpenAI embeddings
* Claude / Anthropic API
* Supabase
* PostgreSQL
* Redis
* Pinecone
* Weaviate
* hosted vector databases
* Docker
* Kubernetes
* LangChain
* LlamaIndex

The project is intentionally local-first and free to run.

There is no required external/paid AI API — embeddings and generation both run through Ollama.

---

# Project Structure

Use this structure:

```text
fastapi-rag-agent/
│
├── CLAUDE.md
├── README.md
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
│
├── data/
│   └── chroma/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── scraper.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag.py
│   ├── api.py
│   └── mcp_server.py
│
├── scripts/
│   └── ingest.py
│
└── eval/
    ├── dataset.json
    └── evaluate.py
```

Keep responsibilities separated.

Do not put scraping, embedding, retrieval, and LLM generation into one large file.

---

# Environment Variables

Use `.env` for secrets.

Expected variables:

```env
OLLAMA_HOST=http://localhost:11434

EMBEDDING_MODEL=nomic-embed-text
LLM_MODEL=llama3.2

CHROMA_PATH=./data/chroma
CHROMA_COLLECTION=fastapi_docs

TOP_K=5

SITEMAP_URL=https://fastapi.tiangolo.com/sitemap.xml

ANSWER_CACHE_MAX_SIZE=256
ANSWER_CACHE_TTL_SECONDS=600

RERANK_CANDIDATE_MULTIPLIER=4

RATE_LIMIT_MAX_REQUESTS=30
RATE_LIMIT_WINDOW_SECONDS=60
```

Never hardcode model names or paths throughout the application; read them from settings.

Never commit `.env`.

`.env.example` may contain variable names but no real credentials.

---

# Local Development

The application is intended to run locally on macOS.

Apple Silicon Macs are preferred because local Ollama inference can use Apple hardware acceleration.

Before running the application, verify:

```bash
ollama --version
```

Verify the embedding model:

```bash
ollama list
```

The expected embedding model is:

```text
nomic-embed-text
```

If missing:

```bash
ollama pull nomic-embed-text
```

The expected local chat/generation model is:

```text
llama3.2
```

If missing:

```bash
ollama pull llama3.2
```

---

# Python Environment

Use a virtual environment.

Create:

```bash
python3 -m venv .venv
```

Activate:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Do not install packages globally unless absolutely necessary.

---

# Ingestion Pipeline

The ingestion pipeline must follow this order:

```text
Sitemap
   ↓
URL discovery
   ↓
HTTP download
   ↓
HTML parsing
   ↓
Content extraction
   ↓
Cleaning
   ↓
Chunking
   ↓
Local embeddings
   ↓
ChromaDB
```

The ingestion pipeline should be idempotent where practical.

Running ingestion multiple times should not unnecessarily create duplicate chunks.

Each chunk should contain metadata such as:

```python
{
    "url": "...",
    "title": "...",
    "source": "...",
    "chunk_index": 0
}
```

---

# Scraper Requirements

The scraper should:

* Read the configured sitemap URL.
* Extract documentation URLs.
* Download pages with reasonable timeouts.
* Use a descriptive User-Agent.
* Handle HTTP failures gracefully.
* Remove irrelevant HTML.
* Extract the main documentation content.
* Preserve headings where possible.
* Preserve code examples where possible.
* Return structured documents.

Do not scrape arbitrary websites unless explicitly requested.

Default source:

```text
https://fastapi.tiangolo.com/
```

---

# Chunking Requirements

Chunking should produce retrieval-friendly chunks.

Initial target:

```text
chunk size: approximately 800–1200 characters/tokens
overlap: approximately 100–200
```

Do not split everything blindly if structural information is available.

Prefer boundaries such as:

1. headings
2. paragraphs
3. code blocks
4. sentences

Avoid extremely small chunks.

Avoid extremely large chunks.

Each chunk must retain its source URL.

---

# Embedding Requirements

Use Ollama for embeddings.

Default model:

```text
nomic-embed-text
```

Embedding generation must be isolated inside:

```text
src/embeddings.py
```

Expose a simple interface such as:

```python
embed_text(text: str) -> list[float]
```

and, where useful:

```python
embed_texts(texts: list[str]) -> list[list[float]]
```

Do not call the LLM for embeddings.

Do not call OpenAI for embeddings.

Embeddings must run locally.

---

# ChromaDB Requirements

Use a persistent ChromaDB client.

Default path:

```text
./data/chroma
```

Default collection:

```text
fastapi_docs
```

The vector store should be isolated inside:

```text
src/vector_store.py
```

The vector store should provide operations equivalent to:

```python
add_documents(...)
search(...)
count(...)
clear(...)
```

Search must return both:

* document content
* metadata/source URL
* similarity/distance information when available

---

# RAG Pipeline

The RAG pipeline must follow:

```text
Question
   ↓
Query embedding
   ↓
Vector search
   ↓
Top-K documents
   ↓
Context construction
   ↓
Local LLM
   ↓
Answer
   ↓
Citations
```

Default:

```text
TOP_K=5
```

Make `TOP_K` configurable.

Do not retrieve the entire database.

---

# Local LLM Requirements

The local LLM (via Ollama) is responsible for answer generation only.

It should NOT be responsible for:

* scraping
* embeddings
* vector search
* document discovery

Use the Ollama Python SDK (chat endpoint).

The LLM model must be configurable through environment variables rather than hardcoded throughout the application.

Example:

```env
LLM_MODEL=llama3.2
```

Use the currently configured/available local model.

Do not assume a model name will remain valid forever.

---

# RAG Prompt Requirements

The system prompt should instruct the local LLM to:

1. Answer using the retrieved documentation.
2. Avoid inventing information.
3. Say when the supplied context is insufficient.
4. Prefer precise technical explanations.
5. Preserve important code examples.
6. Cite relevant source URLs.
7. Distinguish retrieved facts from unsupported assumptions.

Conceptually:

```text
You are a documentation assistant.

Answer the user's question using the supplied documentation context.

Do not invent information that is not supported by the context.

If the context is insufficient, clearly state that the documentation
provided does not contain enough information.

When possible, cite the source URL for the information used.
```

Keep the prompt simple initially.

---

# Citation Requirements

Every retrieved document should retain its URL.

The final response should make it possible to identify where the answer came from.

Preferred structure:

```json
{
  "answer": "...",
  "sources": [
    {
      "title": "...",
      "url": "...",
      "relevance": 0.91
    }
  ]
}
```

Do not fabricate URLs.

Do not generate citations to pages that were not retrieved.

---

# FastAPI Requirements

Expose:

```text
GET /health
POST /ask
```

OpenAPI documentation should work through:

```text
/docs
```

Example request:

```json
{
  "question": "How do I create a POST endpoint in FastAPI?"
}
```

Example response:

```json
{
  "answer": "...",
  "sources": [
    {
      "title": "...",
      "url": "..."
    }
  ]
}
```

The API should not expose internal configuration.

Handle:

* empty questions
* malformed requests
* embedding failures
* ChromaDB failures
* local LLM failures

with useful HTTP errors.

---

# FastAPI Application

The FastAPI app should be in:

```text
src/api.py
```

Run it with:

```bash
uvicorn src.api:app --reload --port 8000
```

Do not start the server automatically when importing `api.py`.

---

# MCP

MCP support should be implemented after the basic RAG pipeline works.

The MCP server should expose tools conceptually similar to:

```text
search_docs
ask_docs
format_citations
kb_status
```

### search_docs

Input:

```text
query
top_k
```

Returns relevant documentation chunks.

### ask_docs

Input:

```text
question
```

Runs the complete RAG pipeline.

### format_citations

Input:

```text
retrieved documents
```

Returns normalized citations.

### kb_status

Returns information such as:

```text
document count
collection name
embedding model
```

Do not duplicate RAG logic inside the MCP server.

The MCP server should call the existing RAG/vector-store modules.

---

# Evaluation

Create a small evaluation dataset.

Example:

```json
[
  {
    "question": "How do I create a GET endpoint in FastAPI?",
    "expected_sources": [
      "https://fastapi.tiangolo.com/"
    ]
  }
]
```

Measure at least:

```text
Hit@K
MRR
```

Where possible.

The initial goal is to verify that relevant documentation appears in the top-K retrieved chunks.

Do not optimize the LLM before retrieval quality is measured.

---

# Testing Strategy

Every major component should be independently testable.

Test:

```text
scraper
chunker
embeddings
vector store
retrieval
RAG
API
```

Prioritize deterministic tests for:

* chunking
* metadata
* vector-store operations
* API validation

Do not make unit tests depend on a running Ollama instance unless specifically testing the integration.

Do not make the entire test suite require a live model call.

---

# Error Handling

Never silently swallow errors.

Bad:

```python
try:
    ...
except:
    pass
```

Preferred:

```python
try:
    ...
except Exception as exc:
    logger.exception("Embedding generation failed")
    raise
```

Use meaningful error messages.

Do not expose secrets in error messages.

---

# Logging

Use Python's standard logging module initially.

Avoid adding a complex logging framework.

Useful events to log:

```text
sitemap discovered
pages scraped
chunks created
documents embedded
documents inserted
query received
retrieval completed
LLM request started
LLM request completed
```

Never log credentials or secrets.

---

# Code Style

Prefer:

* clear Python
* type hints
* small functions
* dependency injection where useful
* descriptive names
* docstrings for public functions
* explicit error handling

Avoid:

* unnecessary abstractions
* premature optimization
* giant classes
* global mutable state
* magic constants
* duplicated logic

Use `snake_case` for Python functions and variables.

Use `PascalCase` for classes.

---

# Architecture Rules

Keep these boundaries:

```text
scraper.py
    ↓
chunker.py
    ↓
embeddings.py
    ↓
vector_store.py
    ↓
rag.py
    ↓
api.py
```

The API layer should not contain vector-search implementation.

The vector-store layer should not call the LLM.

The embedding layer should not know about FastAPI.

The scraper should not know about ChromaDB.

The RAG layer should coordinate retrieval + generation.

MCP should reuse the RAG layer rather than duplicate it.

---

# Cost Constraint

This is intentionally a free/local project.

The following should remain local:

```text
scraping
chunking
embeddings
vector database
retrieval
LLM generation
```

There is no required paid external service. Do not introduce one without explicit approval.

---

# Security

Never commit:

```text
.env
API keys
tokens
credentials
private URLs
```

Use:

```text
.env
```

for local secrets.

Maintain:

```text
.env.example
```

with placeholders.

Before any Git commit, verify that secrets are not staged.

---

# Git

Use small, logical commits.

Suggested commits:

```text
initial project structure
add scraper
add chunking
add local embeddings
add ChromaDB vector store
add ingestion pipeline
add retrieval
add local LLM RAG
add FastAPI API
add citations
add MCP server
add evaluation
```

Do not commit generated ChromaDB files.

Do not commit `.venv`.

---

# Development Order

Implement the project in this order:

## Phase 1 — Environment

* Python environment
* Ollama
* embedding model
* local LLM model
* configuration

## Phase 2 — Ingestion

* sitemap parser
* scraper
* cleaner
* chunker
* local embeddings
* ChromaDB

## Phase 3 — Retrieval

* query embedding
* vector search
* top-K retrieval
* metadata

## Phase 4 — RAG

* context builder
* local LLM integration
* grounded prompting
* citations

## Phase 5 — API

* `/health`
* `/ask`
* validation
* error handling

## Phase 6 — MCP

* `search_docs`
* `ask_docs`
* `format_citations`
* `kb_status`

## Phase 7 — Evaluation

* dataset
* Hit@K
* MRR
* retrieval testing

## Phase 8 — Production Improvements

Only after the above works:

* caching
* incremental ingestion
* better chunking
* reranking
* authentication
* rate limiting
* Docker
* deployment

---

# Important Development Rule

Do not implement all phases at once.

After each phase:

1. Run the code.
2. Test it.
3. Fix errors.
4. Confirm behavior.
5. Only then move to the next phase.

Prefer working incremental changes over large rewrites.

---

# Definition of Done

The project is considered functional when this works:

```bash
ollama list
```

shows the embedding model.

Then:

```bash
python scripts/ingest.py
```

successfully indexes the FastAPI documentation.

Then:

```bash
uvicorn src.api:app --reload --port 8000
```

starts the API.

Then:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I create a POST endpoint in FastAPI?"}'
```

returns:

```json
{
  "answer": "...",
  "sources": [
    {
      "title": "...",
      "url": "..."
    }
  ]
}
```

The answer must be based on retrieved FastAPI documentation rather than the LLM's general knowledge alone.

---

# Primary Goal

Build a clean, understandable RAG application that demonstrates:

```text
Web scraping
      +
Document processing
      +
Local embeddings
      +
Vector search
      +
Retrieval-Augmented Generation
      +
Local LLM
      +
Citations
      +
FastAPI
      +
MCP
      +
Evaluation
```

Keep the implementation simple enough that a developer can understand every component.

Do not add unnecessary frameworks or infrastructure.
