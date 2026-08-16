import re

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def rerank(query: str, results: list[dict], top_k: int, vector_weight: float = 0.7) -> list[dict]:
    """Re-score vector-search candidates with lexical query-term overlap and return the top_k.

    This is a purely local, dependency-free reranking pass: it blends the existing
    vector distance with keyword overlap between the query and each chunk, which helps
    surface chunks that mention the query's specific terms even when their embedding
    similarity is a close call.
    """
    if not results:
        return []

    query_terms = _tokenize(query)
    if not query_terms:
        return results[:top_k]

    max_distance = max(result["distance"] for result in results) or 1.0

    scored: list[tuple[float, dict]] = []
    for result in results:
        vector_score = 1 - (result["distance"] / max_distance)
        content_terms = _tokenize(result["content"])
        overlap = len(query_terms & content_terms) / len(query_terms)
        combined = vector_weight * vector_score + (1 - vector_weight) * overlap
        scored.append((combined, result))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [result for _, result in scored[:top_k]]
