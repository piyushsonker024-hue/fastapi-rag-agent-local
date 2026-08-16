# FastAPI RAG Agent

A local-first, free-to-run Retrieval-Augmented Generation (RAG) agent over the FastAPI documentation.

- Scraping, chunking, embeddings, vector search, and answer generation all run entirely locally (Ollama + ChromaDB).
- No paid external API is required.

See `CLAUDE.md` for the full architecture and development plan.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env

ollama pull nomic-embed-text
ollama pull llama3.2
```

## Usage

```bash
python scripts/ingest.py
uvicorn src.api:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I create a POST endpoint in FastAPI?"}'
```

Re-running `python scripts/ingest.py` is incremental: pages whose content hasn't changed since the
last run are skipped (tracked in `data/ingestion_manifest.json`), so re-runs are fast.

## Web app

A Streamlit chat UI is available as a client of the `/ask` API (make sure the API is running first):

```bash
streamlit run streamlit_app.py
```

Opens at http://localhost:8501. The sidebar shows live knowledge-base status and lets you point it
at a different API base URL if needed.

## Tests

```bash
pytest tests/
```

## Evaluation

```bash
python eval/evaluate.py
```

## Docker

The container runs the FastAPI app only; Ollama keeps running on the host (so it keeps its Apple
Silicon acceleration). ChromaDB data is shared via a volume, so run ingestion on the host first.

```bash
python scripts/ingest.py   # populate ./data/chroma on the host

docker compose up -d
curl http://localhost:8000/health
```

This requires Ollama to be reachable from the container at `http://host.docker.internal:11434`,
which Docker Desktop on macOS handles automatically even though Ollama binds to localhost only.
