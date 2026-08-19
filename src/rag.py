import hashlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ollama import Client

from src.cache import TTLCache
from src.config import get_settings
from src.manifest import manifest_version
from src.reranker import get_reranker
from src.retrieval.hybrid import hybrid_search

logger = logging.getLogger(__name__)

_settings = get_settings()
_client = Client(host=_settings.ollama_host)
_manifest_path = Path(_settings.chroma_path).parent / "ingestion_manifest.json"

_answer_cache: TTLCache[str, "RagResult"] = TTLCache(
    maxsize=_settings.answer_cache_max_size, ttl_seconds=_settings.answer_cache_ttl_seconds
)

# The docs assistant's grounded-generation contract. Kept explicit and enumerable
# (rather than a vague paragraph) so the model has less room to drift into inventing
# APIs/parameters, and so citation validation has a well-defined marker format ([N])
# to check against.
SYSTEM_PROMPT = """You are a FastAPI documentation assistant.

Answer the user's question using ONLY the supplied documentation context below.

Rules:
1. Do not invent APIs, parameters, decorators, configuration options, or behavior
   that are not present in the supplied context.
2. Prefer the documentation's exact wording and examples over general knowledge
   about FastAPI, Starlette, or Python.
3. Clearly distinguish what the documentation explicitly states from any reasonable
   inference you make beyond it (say so explicitly when inferring).
4. If the context is insufficient to answer confidently, say so plainly instead of
   guessing.
5. Cite the source(s) you used with their bracketed number, e.g. [1], matching the
   numbered context blocks below. Only ever cite a number that appears in the
   context - never invent a citation or cite a source you did not use.
6. Preserve important code examples from the context when they're relevant to the
   answer."""

STRICT_CITATION_INSTRUCTIONS = """Your previous answer cited a source that was not
actually present in the documentation context. Regenerate the answer. You may ONLY
use citation markers from this exact set: {allowed_markers}. Do not cite any other
number, and do not include raw URLs that aren't in the context."""


@dataclass
class Source:
    title: str
    url: str
    relevance: float


@dataclass
class RagResult:
    answer: str
    sources: list[Source]


def build_context(results: list[dict]) -> str:
    blocks = [
        f"[{i}] Source: {result['metadata']['url']}\n{result['content']}"
        for i, result in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


# Backward-compatible alias for the previous private name.
_build_context = build_context


def _fallback_relevance(result: dict) -> float:
    """Only used if a caller passes results that never went through a reranker."""
    distance = result.get("distance")
    if distance is None:
        return 0.0
    return max(0.0, min(1.0, 1 - distance))


def dedupe_sources(results: list[dict]) -> list[Source]:
    """Build the deduplicated, best-scoring-first source list shown to users.

    Relevance always comes from the reranker's final `relevance` field (post-fusion,
    post-rerank), not the raw pre-rerank vector distance - see `src/reranker.py` for
    what the score means.
    """
    best_by_url: dict[str, Source] = {}
    for result in results:
        metadata = result["metadata"]
        url = metadata["url"]
        relevance = round(result.get("relevance", _fallback_relevance(result)), 4)
        existing = best_by_url.get(url)
        if existing is None or relevance > existing.relevance:
            best_by_url[url] = Source(title=metadata["title"], url=url, relevance=relevance)
    return sorted(best_by_url.values(), key=lambda source: source.relevance, reverse=True)


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    """Hybrid retrieval (semantic + lexical fusion) followed by reranking.

    Returns the final top_k results, each carrying a `relevance` field in [0, 1]
    that reflects the post-rerank ranking.
    """
    top_k = top_k or _settings.top_k
    candidate_k = top_k * _settings.rerank_candidate_multiplier
    candidates = hybrid_search(question, top_k=candidate_k)
    reranker = get_reranker(_settings)
    results = reranker.rerank(question, candidates, top_k=top_k)
    logger.info(
        "retrieval completed: %d chunks (reranked from %d candidates)", len(results), len(candidates)
    )
    return results


def generate_answer(
    question: str,
    results: list[dict],
    extra_system_instructions: str | None = None,
    client: Client | None = None,
) -> str:
    """Grounded answer generation over already-retrieved `results` (see `retrieve`).

    Accepts an optional `client` override so callers that manage their own Ollama
    client (e.g. `DocsAgent`, for consistent mocking/testing) don't end up talking to
    two different client instances.
    """
    if not results:
        return (
            "The documentation provided does not contain enough information "
            "to answer this question."
        )

    context = build_context(results)
    user_prompt = f"Documentation context:\n\n{context}\n\nQuestion: {question}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if extra_system_instructions:
        messages.append({"role": "system", "content": extra_system_instructions})
    messages.append({"role": "user", "content": user_prompt})

    logger.info("LLM request started")
    try:
        response = (client or _client).chat(model=_settings.llm_model, messages=messages)
    except Exception:
        logger.exception("LLM generation failed")
        raise
    logger.info("LLM request completed")
    return response["message"]["content"]


def stream_answer(
    question: str,
    results: list[dict],
    extra_system_instructions: str | None = None,
    client: Client | None = None,
) -> Iterator[str]:
    """Stream the final answer token-by-token via Ollama. Retrieval/reranking must
    already be done (this only streams generation, per the agent's non-streaming
    tool phases followed by a streamed final answer). Citation validation is not
    applied to streamed answers (see `/ask/stream` docs)."""
    if not results:
        yield (
            "The documentation provided does not contain enough information "
            "to answer this question."
        )
        return

    context = build_context(results)
    user_prompt = f"Documentation context:\n\n{context}\n\nQuestion: {question}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if extra_system_instructions:
        messages.append({"role": "system", "content": extra_system_instructions})
    messages.append({"role": "user", "content": user_prompt})

    try:
        stream = (client or _client).chat(model=_settings.llm_model, messages=messages, stream=True)
        for chunk in stream:
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content
    except Exception:
        logger.exception("Streaming LLM generation failed")
        raise


def cache_key(question: str, top_k: int) -> str:
    """Cache key incorporating the question, retrieval size, active model
    configuration, and a knowledge-base version fingerprint, so cached answers are
    never served after the model config changes or ingestion updates the KB."""
    fingerprint = "::".join(
        [
            question.strip().lower(),
            str(top_k),
            _settings.llm_model,
            _settings.embedding_model,
            manifest_version(_manifest_path),
        ]
    )
    return hashlib.sha256(fingerprint.encode()).hexdigest()


def clear_answer_cache() -> None:
    _answer_cache.clear()


def ask(question: str, top_k: int | None = None) -> RagResult:
    """Direct, single-shot retrieve-then-generate path (no agent loop/query rewriting).

    Kept for simple programmatic use and as the building block the agent's final
    generation step reuses; the HTTP API's `/ask` endpoint now runs the full agent
    (see `src/agent.py`) instead of calling this directly.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    top_k = top_k or _settings.top_k

    key = cache_key(question, top_k)
    cached = _answer_cache.get(key)
    if cached is not None:
        logger.info("answer cache hit: %s", question)
        return cached

    logger.info("query received: %s", question)
    results = retrieve(question, top_k)

    answer = generate_answer(question, results)
    sources = dedupe_sources(results) if results else []

    result = RagResult(answer=answer, sources=sources)
    _answer_cache.set(key, result)
    return result
