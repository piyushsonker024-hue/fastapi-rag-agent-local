from __future__ import annotations

import json
import logging
import re
from typing import Protocol

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


class Reranker(Protocol):
    """Interface every reranker implementation satisfies, so the retrieval pipeline
    can swap in a stronger local reranker later without touching callers."""

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]: ...


class HybridReranker:
    """Default, lightweight reranker: blends the upstream fusion/vector score with
    lexical query-term overlap and produces a final normalized `relevance` in [0, 1]
    on each result.

    `relevance` is a *ranking* signal, not a calibrated probability of correctness:
    1.0 means "this chunk is the reranker's best available match for the query
    among the current candidates", 0.0 means "no meaningful match" (no shared
    terms and a low base similarity). It reflects the final ranking (post-fusion,
    post-rerank), unlike the earlier implementation which derived the score shown
    to users from the raw pre-rerank vector distance.

    Requires no model download and runs comfortably on a 16 GB Mac.
    """

    def __init__(self, base_weight: float = 0.7):
        self._base_weight = base_weight

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []

        query_terms = _tokenize(query)

        has_fusion_score = any("fusion_score" in c for c in candidates)
        max_distance = 1.0
        if not has_fusion_score:
            max_distance = max((c.get("distance") or 0.0) for c in candidates) or 1.0

        scored: list[tuple[float, dict]] = []
        for candidate in candidates:
            if has_fusion_score:
                base_score = candidate.get("fusion_score", 0.0)
            else:
                distance = candidate.get("distance") or 0.0
                base_score = 1 - (distance / max_distance)
            base_score = max(0.0, min(1.0, base_score))

            if query_terms:
                content_terms = _tokenize(candidate["content"])
                overlap = len(query_terms & content_terms) / len(query_terms)
            else:
                overlap = 0.0

            combined = self._base_weight * base_score + (1 - self._base_weight) * overlap
            combined = max(0.0, min(1.0, combined))
            scored.append((combined, candidate))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        results = []
        for score, candidate in scored[:top_k]:
            result = dict(candidate)
            result["relevance"] = round(score, 4)
            results.append(result)
        return results


class LLMReranker:
    """Optional, stronger reranker that asks the local Ollama chat model to score each
    candidate's relevance (0-10) via a constrained prompt returning structured JSON.

    Not required for the default installation - enable with `RERANKER_BACKEND=llm`.
    Falls back to `HybridReranker` on any inference or parsing failure, so a flaky or
    verbose model response never breaks retrieval.
    """

    def __init__(self, client, model: str, fallback: Reranker | None = None):
        self._client = client
        self._model = model
        self._fallback = fallback or HybridReranker()

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        try:
            return self._rerank_with_llm(query, candidates, top_k)
        except Exception:
            logger.exception("LLM reranking failed, falling back to HybridReranker")
            return self._fallback.rerank(query, candidates, top_k)

    def _rerank_with_llm(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        numbered = "\n\n".join(f"[{i}] {c['content'][:500]}" for i, c in enumerate(candidates))
        prompt = (
            "Rate how relevant each numbered passage is to the question, on a 0-10 scale "
            "(10 = directly answers the question, 0 = unrelated).\n\n"
            f"Question: {query}\n\nPassages:\n{numbered}\n\n"
            'Respond with ONLY a JSON array, e.g. [{"index": 0, "score": 7}]. '
            "No prose, no explanation."
        )
        response = self._client.chat(model=self._model, messages=[{"role": "user", "content": prompt}])
        content = response["message"]["content"]
        scores = json.loads(_extract_json_array(content))

        by_index = {int(item["index"]): float(item["score"]) for item in scores}

        scored = []
        for i, candidate in enumerate(candidates):
            raw = by_index.get(i, 0.0)
            relevance = max(0.0, min(1.0, raw / 10))
            result = dict(candidate)
            result["relevance"] = round(relevance, 4)
            scored.append(result)

        scored.sort(key=lambda r: r["relevance"], reverse=True)
        return scored[:top_k]


def _extract_json_array(text: str) -> str:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON array found in reranker response")
    return text[start : end + 1]


def get_reranker(settings=None) -> Reranker:
    from src.config import get_settings

    settings = settings or get_settings()
    if settings.reranker_backend == "llm":
        from ollama import Client

        client = Client(host=settings.ollama_host)
        return LLMReranker(client=client, model=settings.llm_model)
    return HybridReranker()


def rerank(query: str, results: list[dict], top_k: int, vector_weight: float = 0.7) -> list[dict]:
    """Backward-compatible functional entry point wrapping `HybridReranker`."""
    return HybridReranker(base_weight=vector_weight).rerank(query, results, top_k)
