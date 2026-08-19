import logging
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent import get_agent
from src.config import get_settings
from src.rate_limiter import RateLimiter
from src.vector_store import count

_settings = get_settings()
logging.basicConfig(
    level=logging.DEBUG if _settings.debug_logging else logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="FastAPI RAG Agent")

_rate_limiter = RateLimiter(
    max_requests=_settings.rate_limit_max_requests,
    window_seconds=_settings.rate_limit_window_seconds,
)

_RATE_LIMITED_PATHS = {"/ask", "/ask/stream"}


@app.middleware("http")
async def rate_limit_ask(request: Request, call_next):
    if request.url.path in _RATE_LIMITED_PATHS and request.method == "POST":
        client_key = request.client.host if request.client else "unknown"
        if not _rate_limiter.allow(client_key):
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded, please slow down."},
            )
    return await call_next(request)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    started_at = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - started_at) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.debug(
        "request completed: id=%s path=%s status=%d duration_ms=%.1f",
        request_id,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = Field(
        default=None,
        description="Optional session identifier for bounded conversation memory across turns.",
    )


class SourceOut(BaseModel):
    title: str
    url: str
    relevance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    metadata: dict | None = None


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    try:
        document_count = count()
    except Exception:
        logger.exception("Health check failed to reach the vector store")
        raise HTTPException(status_code=503, detail="Vector store unavailable")

    return {
        "status": "ok",
        "collection": settings.chroma_collection,
        "document_count": document_count,
        "embedding_model": settings.embedding_model,
        "llm_model": settings.llm_model,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    started_at = time.perf_counter()
    try:
        result = get_agent().run(request.question, session_id=request.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Agent pipeline failed for question: %s", request.question)
        raise HTTPException(status_code=502, detail="Failed to generate an answer") from exc

    logger.info(
        "ask completed: iterations=%s retrieval_count=%s cache_hit=%s duration_ms=%.1f",
        result.metadata.get("agent_iterations"),
        result.metadata.get("retrieval_count"),
        result.metadata.get("cache_hit"),
        (time.perf_counter() - started_at) * 1000,
    )

    return AskResponse(
        answer=result.answer,
        sources=[
            SourceOut(title=source.title, url=source.url, relevance=source.relevance)
            for source in result.sources
        ],
        metadata=result.metadata,
    )


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Streams the final generated answer as plain text chunks. Retrieval, query
    rewriting, and evidence evaluation still run synchronously first (see
    `DocsAgent.stream`); only token generation is streamed, and `/ask` remains the
    non-streaming endpoint for clients that want a single JSON response."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    try:

        def token_stream():
            try:
                yield from get_agent().stream(request.question, session_id=request.session_id)
            except Exception:
                logger.exception("Streaming agent pipeline failed for question: %s", request.question)
                yield "\n[error: failed to generate an answer]"

        return StreamingResponse(token_stream(), media_type="text/plain")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
