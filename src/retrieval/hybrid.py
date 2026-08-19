import logging

from src.config import get_settings
from src.retrieval.lexical import lexical_search
from src.retrieval.semantic import semantic_search

logger = logging.getLogger(__name__)


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return dict.fromkeys(scores, 1.0)
    return {key: (value - lo) / (hi - lo) for key, value in scores.items()}


def hybrid_search(
    query: str,
    top_k: int,
    semantic_weight: float | None = None,
    lexical_weight: float | None = None,
) -> list[dict]:
    """Fuse semantic (vector) and lexical (BM25) retrieval into one ranked candidate list.

    Each candidate's semantic distance and BM25 score are independently normalized to
    [0, 1] across the current result set, then combined with configurable weights into
    a `fusion_score`. This is a transparent, dependency-free normalized-weighted-score
    fusion (an alternative to reciprocal rank fusion that actually uses the configured
    weights, not just rank position). Downstream reranking (see `src/reranker.py`)
    consumes `fusion_score` and produces the final relevance shown to users.
    """
    settings = get_settings()
    semantic_weight = settings.semantic_weight if semantic_weight is None else semantic_weight
    lexical_weight = settings.lexical_weight if lexical_weight is None else lexical_weight
    total_weight = semantic_weight + lexical_weight
    if total_weight <= 0:
        semantic_weight, lexical_weight, total_weight = 0.5, 0.5, 1.0
    semantic_weight /= total_weight
    lexical_weight /= total_weight

    semantic_results = semantic_search(query, top_k=top_k)
    lexical_results = lexical_search(query, top_k=top_k)

    # Chroma distance: lower is better -> negate before min-max normalizing to a similarity.
    semantic_similarity = {r["id"]: -r["distance"] for r in semantic_results}
    lexical_scores = {r["id"]: r["score"] for r in lexical_results}

    semantic_norm = _normalize(semantic_similarity)
    lexical_norm = _normalize(lexical_scores)

    merged: dict[str, dict] = {}
    for result in semantic_results:
        merged[result["id"]] = {
            **result,
            "semantic_score": semantic_norm.get(result["id"], 0.0),
            "lexical_score": 0.0,
        }
    for result in lexical_results:
        entry = merged.get(result["id"])
        if entry is None:
            entry = {**result, "semantic_score": 0.0, "lexical_score": 0.0, "distance": None}
            merged[result["id"]] = entry
        entry["lexical_score"] = lexical_norm.get(result["id"], 0.0)

    for entry in merged.values():
        entry["fusion_score"] = (
            semantic_weight * entry["semantic_score"] + lexical_weight * entry["lexical_score"]
        )

    ranked = sorted(merged.values(), key=lambda r: r["fusion_score"], reverse=True)
    logger.info(
        "hybrid retrieval: %d semantic + %d lexical candidates -> %d fused",
        len(semantic_results),
        len(lexical_results),
        len(ranked),
    )
    return ranked[:top_k]
