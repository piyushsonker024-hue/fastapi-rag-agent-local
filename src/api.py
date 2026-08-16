import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import get_settings
from src.rag import ask as rag_ask
from src.rate_limiter import RateLimiter
from src.vector_store import count

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="FastAPI RAG Agent")

_settings = get_settings()
_rate_limiter = RateLimiter(
    max_requests=_settings.rate_limit_max_requests,
    window_seconds=_settings.rate_limit_window_seconds,
)


@app.middleware("http")
async def rate_limit_ask(request: Request, call_next):
    if request.url.path == "/ask" and request.method == "POST":
        client_key = request.client.host if request.client else "unknown"
        if not _rate_limiter.allow(client_key):
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded, please slow down."},
            )
    return await call_next(request)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class SourceOut(BaseModel):
    title: str
    url: str
    relevance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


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

    try:
        result = rag_ask(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG pipeline failed for question: %s", request.question)
        raise HTTPException(status_code=502, detail="Failed to generate an answer") from exc

    return AskResponse(
        answer=result.answer,
        sources=[
            SourceOut(title=source.title, url=source.url, relevance=source.relevance)
            for source in result.sources
        ],
    )
