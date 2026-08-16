import logging
from dataclasses import dataclass

from ollama import Client

from src.cache import TTLCache
from src.config import get_settings
from src.embeddings import embed_text
from src.reranker import rerank
from src.vector_store import search

logger = logging.getLogger(__name__)

_settings = get_settings()
_client = Client(host=_settings.ollama_host)
_answer_cache: TTLCache[tuple[str, int], "RagResult"] = TTLCache(
    maxsize=_settings.answer_cache_max_size, ttl_seconds=_settings.answer_cache_ttl_seconds
)

SYSTEM_PROMPT = """You are a documentation assistant.

Answer the user's question using the supplied documentation context.

Do not invent information that is not supported by the context.

If the context is insufficient, clearly state that the documentation
provided does not contain enough information.

When possible, cite the source URL for the information used."""


@dataclass
class Source:
    title: str
    url: str
    relevance: float


@dataclass
class RagResult:
    answer: str
    sources: list[Source]


def _build_context(results: list[dict]) -> str:
    blocks = [
        f"[{i}] Source: {result['metadata']['url']}\n{result['content']}"
        for i, result in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


def _distance_to_relevance(distance: float) -> float:
    return max(0.0, min(1.0, 1 - distance))


def dedupe_sources(results: list[dict]) -> list[Source]:
    best_by_url: dict[str, Source] = {}
    for result in results:
        metadata = result["metadata"]
        url = metadata["url"]
        relevance = round(_distance_to_relevance(result["distance"]), 3)
        existing = best_by_url.get(url)
        if existing is None or relevance > existing.relevance:
            best_by_url[url] = Source(title=metadata["title"], url=url, relevance=relevance)
    return sorted(best_by_url.values(), key=lambda source: source.relevance, reverse=True)


def ask(question: str, top_k: int | None = None) -> RagResult:
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    top_k = top_k or _settings.top_k

    cache_key = (question.strip().lower(), top_k)
    cached = _answer_cache.get(cache_key)
    if cached is not None:
        logger.info("answer cache hit: %s", question)
        return cached

    logger.info("query received: %s", question)
    query_embedding = embed_text(question)

    candidate_k = top_k * _settings.rerank_candidate_multiplier
    candidates = search(query_embedding, top_k=candidate_k)
    results = rerank(question, candidates, top_k=top_k)
    logger.info("retrieval completed: %d chunks (reranked from %d candidates)", len(results), len(candidates))

    if not results:
        empty_result = RagResult(
            answer=(
                "The documentation provided does not contain enough information "
                "to answer this question."
            ),
            sources=[],
        )
        _answer_cache.set(cache_key, empty_result)
        return empty_result

    context = _build_context(results)
    user_prompt = f"Documentation context:\n\n{context}\n\nQuestion: {question}"

    logger.info("LLM request started")
    try:
        response = _client.chat(
            model=_settings.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception:
        logger.exception("LLM generation failed")
        raise
    logger.info("LLM request completed")

    answer = response["message"]["content"]
    sources = dedupe_sources(results)

    result = RagResult(answer=answer, sources=sources)
    _answer_cache.set(cache_key, result)
    return result
