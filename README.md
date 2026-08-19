# FastAPI RAG Agent

A local-first, free-to-run **agentic** Retrieval-Augmented Generation system over the
FastAPI documentation.

- Scraping, chunking, embeddings, vector search, lexical search, reranking, and
  answer generation all run entirely locally (Ollama + ChromaDB).
- **No paid API is required, ever.** No OpenAI, Anthropic, Cohere, Pinecone, or other
  cloud service is used anywhere in this project.
- No Redis, Docker, or other external service is required for local development.
- Runs comfortably on a 16 GB RAM Mac without a GPU (Apple Silicon gets a speed boost
  from Ollama's Metal acceleration, but isn't required).

See `CLAUDE.md` for the original development plan/instructions this project grew from.

## 1. Architecture

```text
                         INGESTION (scripts/ingest.py)
                                    │
                    sitemap → scraper → chunker
                                    │
                       Ollama embeddings (local)
                                    │
                                ChromaDB
                     (delete-then-upsert per changed URL,
                      deleted pages cleaned up too — see §7)
                                    │
                                    │
                              QUERY (src/agent.py)
                                    │
                    ┌───────────────────────────────┐
                    │      DocsAgent.run(question)   │
                    └───────────────────────────────┘
                                    │
                     conversational? ──yes──▶ answer directly (no retrieval)
                                    │no
                                    ▼
                 ┌─── iterate up to MAX_AGENT_ITERATIONS ───┐
                 │                                           │
                 │  search_docs(query)                       │
                 │   └─ hybrid retrieval (src/retrieval/)     │
                 │        ├─ semantic (Ollama embeddings)     │
                 │        └─ lexical (BM25, pure Python)      │
                 │      → fusion (weighted, configurable)     │
                 │      → reranking (src/reranker.py)         │
                 │        → normalized relevance in [0, 1]    │
                 │                                             │
                 │  check_evidence(query, results)            │
                 │   └─ deterministic thresholds               │
                 │       (+ optional local LLM judge)          │
                 │                                             │
                 │  sufficient? ──yes──▶ break                │
                 │  no  → rewrite_query() (local LLM) → loop  │
                 └─────────────────────────────────────────────┘
                                    │
                        generate_answer() (src/rag.py)
                        grounded, cites [N] markers
                                    │
                        validate_citations() (src/citation_validator.py)
                        invalid? → regenerate once with a stricter prompt
                                    │
                              AgentResult
                                    │
                       ┌────────────┴────────────┐
                       │            │             │
                   FastAPI        MCP        Streamlit
                 /ask, /ask/stream            (chat UI)
```

### Project layout

```text
src/
├── api.py                 FastAPI app: /health, /ask, /ask/stream
├── agent.py                The agent: DocsAgent, tools, decision loop
├── rag.py                   retrieve() + generate_answer()/stream_answer(), the
                              direct (non-agentic) `ask()` entry point, and the
                              answer cache
├── retrieval/
│   ├── semantic.py           vector search (Ollama embeddings + ChromaDB)
│   ├── lexical.py            pure-Python BM25 over the vector store's chunks
│   └── hybrid.py             weighted fusion of semantic + lexical candidates
├── reranker.py               Reranker interface: HybridReranker (default),
                              optional LLMReranker
├── citation_validator.py     verifies [N]/URL citations against retrieved evidence
├── conversation.py           bounded, in-memory, optional session history
├── ingestion.py               sync_documents(): the incremental-ingestion core
├── manifest.py                content-hash manifest + KB version fingerprint
├── models.py                  AgentState/EvidenceEvaluation/etc. dataclasses
├── embeddings.py               Ollama embedding client
├── vector_store.py             ChromaDB wrapper (add/search/delete_by_url/...)
├── chunker.py                  heading/code-aware chunking
├── scraper.py                   sitemap + HTML → ScrapedDocument
├── cache.py                     generic in-memory TTL cache
├── rate_limiter.py               in-memory sliding-window limiter
├── config.py                     centralized Settings (env vars)
└── mcp_server.py                  MCP tools, reusing the agent/retrieval layers

scripts/ingest.py     thin driver: scrape → src.ingestion.sync_documents → save
eval/evaluate.py       retrieval + optional answer/citation/system metrics
streamlit_app.py        chat UI (streaming by default)
```

## 2. Local-only design

Everything that touches a model runs through Ollama:

- **Embeddings**: `nomic-embed-text` via `src/embeddings.py`.
- **Generation, query rewriting, evidence judging, LLM reranking**: `llama3.2` (or
  whatever `LLM_MODEL` is set to) via `src/agent.py` / `src/rag.py`.

No other network calls happen at query time except to `OLLAMA_HOST` (default
`http://localhost:11434`) and to ChromaDB's local on-disk store. Ingestion is the one
step that talks to the internet (fetching the FastAPI docs sitemap/pages).

## 3. Ollama setup

```bash
ollama --version
ollama pull nomic-embed-text
ollama pull llama3.2
ollama list   # confirm both models are present
```

### Recommended models for 16 GB RAM

| Purpose | Default | Size | Notes |
|---|---|---|---|
| Embeddings | `nomic-embed-text` | ~275 MB | Small, fast, good enough for this corpus |
| Generation / agent reasoning | `llama3.2` (3B) | ~2 GB | Fits comfortably alongside the embedding model |

Both models total well under 3 GB, leaving plenty of headroom on a 16 GB Mac.
**Avoid running two large (7B+) models simultaneously** — the agent only ever needs
one chat model loaded (the same `LLM_MODEL` is reused for generation, query
rewriting, evidence judging, and citation regeneration), so there's no reason to
configure a second, larger model unless you have RAM to spare and want higher answer
quality; `llama3.1:8b` or `qwen2.5:7b` are reasonable upgrades if so.

## 4. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

No new dependencies were introduced for the agentic upgrade — BM25 lexical search is
hand-rolled in pure Python (`src/retrieval/lexical.py`), and the retrieval/agent/
citation layers use only the standard library plus the packages already in
`requirements.txt`.

## 5. Ingestion

```bash
python scripts/ingest.py
```

Incremental and idempotent:

- Unchanged pages (same content hash as last run) are skipped entirely.
- **Changed pages have all of their previously indexed chunks deleted before the new
  chunks are inserted** (`vector_store.delete_by_url`), so a page that now produces
  *fewer* chunks than before doesn't leave orphaned trailing chunks in ChromaDB.
- **Pages removed from the sitemap** have their chunks deleted and are dropped from
  the manifest.
- Running ingestion repeatedly with no source changes creates no duplicates (chunk
  IDs are deterministic, derived from `(url, chunk_index)`, and use upsert).

State is tracked in `data/ingestion_manifest.json` (`url → content hash`). Its mtime
also acts as a cheap "knowledge base version" fingerprint that's mixed into the
answer cache key, so **the API never serves a stale cached answer from before an
ingestion run**, without needing to explicitly invalidate anything.

## 6. Running the API

```bash
uvicorn src.api:app --reload --port 8000
```

- `GET /health` — status, document count, active models.
- `POST /ask` — the agentic pipeline, non-streaming, same response shape as before
  plus an optional `metadata` object:

  ```bash
  curl -X POST http://localhost:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"question":"How do I create a POST endpoint in FastAPI?"}'
  ```

  ```json
  {
    "answer": "...",
    "sources": [{"title": "...", "url": "...", "relevance": 0.91}],
    "metadata": {
      "agent_iterations": 1,
      "retrieval_count": 5,
      "cache_hit": false,
      "evidence_sufficient": true,
      "evidence_score": 0.87,
      "query_rewrites": 0,
      "final_query": "How do I create a POST endpoint in FastAPI?"
    }
  }
  ```

  Existing clients that only read `answer`/`sources` keep working unmodified.

- `POST /ask/stream` — streams only the final generated answer as plain text
  (`text/plain`, chunked). Retrieval, query rewriting, and evidence evaluation still
  run synchronously first; citation validation/regeneration is skipped for streamed
  answers (not meaningful on partial output — see Limitations).

Both `/ask` and `/ask/stream` accept an optional `session_id` for bounded
conversation memory (see §11).

## 7. Running Streamlit

```bash
streamlit run streamlit_app.py
```

Opens at http://localhost:8501. Streams answers by default (toggle in the sidebar),
shows sources and an "Agent details" panel (iterations, retrieved-chunk count, query
rewrites, cache hit), and keeps a per-browser-session `session_id` for conversation
memory. The sidebar also shows live knowledge-base status.

## 8. MCP

```bash
python src/mcp_server.py
```

Tools, all backed by the same retrieval/agent code the HTTP API uses (no duplicated
logic):

- `search_docs(query, top_k)` — hybrid retrieval + reranking.
- `ask_docs(question, session_id=None)` — the full agent pipeline.
- `format_citations(documents)` — dedupe/normalize a list of retrieved documents.
- `kb_status()` — document count, collection, active models, agent config.

## 9. Agent behavior

`src/agent.py`'s `DocsAgent` replaces the old straight-line
`retrieve → generate` pipeline with an iterative loop (see the diagram in §1):

1. **Conversational short-circuit**: exact greetings/small talk (`hi`, `thanks`,
   `bye`, ...) skip retrieval entirely and get a direct, non-grounded reply. This is
   a small, explicit allow-list (see Limitations) rather than an LLM intent
   classifier, to keep the fast path fast and predictable.
2. **search_docs**: hybrid retrieval (semantic + BM25 fusion) + reranking, reusing
   `rag.retrieve` — never duplicated.
3. **check_evidence**: deterministic signals (relevance threshold, minimum chunk
   count, query-term coverage, source diversity) decide sufficiency. An optional
   local LLM judge (`EVIDENCE_LLM_JUDGE=true`) can additionally veto a "sufficient"
   verdict via structured JSON output — it can only make the check stricter, never
   bypass the deterministic thresholds, and any malformed JSON is ignored in favor of
   the deterministic result.
4. **rewrite_query**: if evidence is insufficient and iterations remain, asks the
   local LLM for a better search query via a tightly constrained prompt (single line,
   no explanation). Falls back to the original query on any failure or empty output —
   query rewriting can never break retrieval.
5. Repeats up to `MAX_AGENT_ITERATIONS` (default 3). The agent never re-issues an
   identical search: if a rewrite produces the same query (or fails), the loop stops
   rather than looping pointlessly.
6. **generate_answer**: grounded generation with an explicit rules list (no invented
   APIs/parameters, cite with `[N]`, distinguish stated-vs-inferred, say so when
   evidence is insufficient) — see `SYSTEM_PROMPT` in `src/rag.py`.
7. **validate_citations**: every `[N]` marker and raw URL in the answer is checked
   against the evidence actually supplied. Invalid citations trigger one regeneration
   attempt with a stricter prompt (`MAX_CITATION_REGENERATION_ATTEMPTS`, default 1);
   if still invalid, the answer is prefixed with a caveat and only verified sources
   are returned.

All of this is inspectable via `AgentState.actions` (`ActionType.SEARCH`,
`REWRITE_QUERY`, `EVIDENCE_CHECK`, `GENERATE_ANSWER`, `VALIDATE_CITATIONS`, `STOP`) —
useful for debugging or extending the loop.

### Relevance scores

`relevance` in `sources`/API responses comes from the **reranker's final score**
(post-fusion, post-rerank), not the raw pre-rerank vector distance — this was a
correctness bug in the original implementation (the displayed score didn't reflect
reranking). It's a ranking signal in `[0, 1]`, **not a calibrated probability**: `1.0`
means "the reranker's best available match among the current candidates," `0.0`
means "no meaningful match." See `HybridReranker`'s docstring in `src/reranker.py`.

## 10. Configuration

All settings are centralized in `src/config.py` (`pydantic-settings`, reads `.env`).
See `.env.example` for the full list with defaults; highlights:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `EMBEDDING_MODEL` / `LLM_MODEL` | `nomic-embed-text` / `llama3.2` | Local models |
| `TOP_K` / `RERANK_CANDIDATE_MULTIPLIER` | `5` / `4` | Retrieval sizing |
| `SEMANTIC_WEIGHT` / `LEXICAL_WEIGHT` | `0.7` / `0.3` | Hybrid fusion weights (auto-normalized) |
| `RERANKER_BACKEND` | `hybrid` | `hybrid` (default) or `llm` (slower, optional) |
| `MAX_AGENT_ITERATIONS` | `3` | Agent loop bound |
| `MIN_RELEVANCE_SCORE` / `MIN_EVIDENCE_CHUNKS` | `0.3` / `2` | Evidence sufficiency thresholds |
| `EVIDENCE_LLM_JUDGE` | `false` | Optional LLM evidence veto |
| `MAX_CITATION_REGENERATION_ATTEMPTS` | `1` | Citation-fix retry budget |
| `MAX_CONVERSATION_MESSAGES` | `10` | Bounded session history |
| `ANSWER_CACHE_MAX_SIZE` / `ANSWER_CACHE_TTL_SECONDS` | `256` / `600` | In-memory answer cache |
| `RATE_LIMIT_MAX_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `30` / `60` | In-memory rate limiter |
| `DEBUG_LOGGING` | `false` | Verbose per-request logging |

No model names or paths are hardcoded elsewhere in the source — everything reads
from `Settings`.

## 11. Conversation memory (optional)

Pass a `session_id` to `/ask`, `/ask/stream`, or `ask_docs` (MCP) to enable bounded,
in-memory conversation history (`src/conversation.py`, `deque(maxlen=MAX_CONVERSATION_MESSAGES)`
per session). History is included as clearly-labeled *non-authoritative* context in
the query-rewrite and generation prompts (e.g. to resolve "it"/"that" in a follow-up)
— **it never overrides retrieved documentation evidence**, which remains the source
of truth for citations and grounding. There's no persistence and no unlimited growth,
so no Redis/database is needed.

## 12. Evaluation

```bash
python eval/evaluate.py                    # retrieval only, no LLM required
python eval/evaluate.py --with-answers      # + full agent run per question (needs Ollama)
python eval/evaluate.py --with-answers --judge   # + optional local LLM-as-judge
```

Retrieval metrics: Hit@1/@3/@5, MRR, nDCG. With `--with-answers`: total/agent-iteration
latency, cache hit rate, citation coverage/context precision against the dataset's
`expected_sources`, and (with `--judge`) LLM-judged relevance/faithfulness/
groundedness on a 0–10 scale, scored by the local `LLM_MODEL` — never a paid API.

## 13. Testing

```bash
pytest tests/
```

64 tests, all deterministic and fast (no Ollama or network required) — Ollama calls
are mocked with a small `FakeOllamaClient` throughout `tests/test_agent.py`. Covers:
ingestion correctness (changed/fewer/more chunks, deletion, idempotency, deterministic
IDs), retrieval (semantic/lexical/hybrid/reranking/score normalization), the agent's
decision loop (simple/ambiguous questions, rewriting, max iterations, evidence
sufficiency, malformed LLM JSON), citation validation, the MCP tools, and the API
(`/ask`, `/ask/stream`, validation, rate limiting).

## 14. Troubleshooting

- **`/health` returns 503`**: ChromaDB path doesn't exist yet or is unreadable — run
  `python scripts/ingest.py` first.
- **Agent answers are slow**: the first LLM call after Ollama starts pays a model
  load cost; subsequent calls are faster. Each `/ask` call can make several LLM
  round-trips (rewrite, up to `MAX_AGENT_ITERATIONS` searches, generation, possibly
  one citation regeneration) — this is expected agentic latency, not a bug. Reduce
  `MAX_AGENT_ITERATIONS` or disable `EVIDENCE_LLM_JUDGE` to speed things up.
- **Docker container can't reach Ollama**: see the Docker section below —
  `host.docker.internal` must resolve, which Docker Desktop on macOS handles
  automatically.
- **Stale-looking answers after re-ingesting**: shouldn't happen — the cache key
  includes a knowledge-base version fingerprint (manifest mtime). If it does, restart
  the API process.

## 15. Limitations

- The "is this a greeting, skip retrieval" check (§9.1) is a small literal allow-list,
  not an intent classifier — phrasings outside it (`"hi there"`, `"thanks a bunch!"`)
  fall through to full retrieval and still produce a reasonable, if unnecessary,
  grounded-or-not answer.
- Streamed answers (`/ask/stream`) skip citation validation/regeneration — validating
  and re-generating requires the complete text, which defeats token-by-token
  streaming. Use `/ask` when strict citation verification matters more than latency.
- The lexical BM25 index is rebuilt in-process when the vector store's chunk count
  changes; it's not persisted, so the first query after a process restart pays a
  small (sub-second, for this corpus size) rebuild cost.
- `EVIDENCE_LLM_JUDGE` and `RERANKER_BACKEND=llm` add real LLM round-trips and are
  off by default for latency reasons; they're implemented and tested but not the
  default path.
- The answer cache and rate limiter are in-memory and per-process by design (no
  Redis) — fine for local/single-process use, but state doesn't survive a restart and
  isn't shared across multiple API processes/workers.
- Concurrent writes to the same ChromaDB path from multiple processes (e.g. running
  `scripts/ingest.py` while the API is also writing) aren't supported — the intended
  workflow is ingest, then serve, as in the original project.

## Docker

The container runs the FastAPI app only; Ollama keeps running on the host (so it
keeps its Apple Silicon acceleration). ChromaDB data is shared via a volume, so run
ingestion on the host first.

```bash
python scripts/ingest.py   # populate ./data/chroma on the host

docker compose up -d
curl http://localhost:8000/health
```

This requires Ollama to be reachable from the container at
`http://host.docker.internal:11434`, which Docker Desktop on macOS handles
automatically even though Ollama binds to localhost only.
