"""Validates that an LLM-generated answer only cites sources that were actually
retrieved and supplied to it as evidence, so the agent never returns a fabricated
citation to a page the retrieval pipeline never found.
"""

import re

from src.models import CitationValidationResult, RetrievedDocument

_MARKER_RE = re.compile(r"\[(\d+)\]")
_URL_RE = re.compile(r"https?://[^\s\)\]\"']+")


def extract_citation_markers(answer: str) -> list[int]:
    """Numbered citation markers like `[1]`, matching `_build_context`'s numbering."""
    return sorted({int(m) for m in _MARKER_RE.findall(answer)})


def extract_cited_urls(answer: str) -> list[str]:
    return sorted(set(_URL_RE.findall(answer)))


def validate_citations(answer: str, evidence: list[dict]) -> CitationValidationResult:
    """Check that every citation marker/URL in `answer` corresponds to a document in
    `evidence` (the same ordered, 1-indexed list of context documents supplied to the
    LLM). Returns which citations verified successfully and which didn't.
    """
    valid_urls = {doc["metadata"]["url"] for doc in evidence}
    max_marker = len(evidence)

    markers = extract_citation_markers(answer)
    invalid_markers = [f"[{m}]" for m in markers if m < 1 or m > max_marker]
    verified_indices = {m for m in markers if 1 <= m <= max_marker}

    cited_urls = extract_cited_urls(answer)
    invalid_urls = [url for url in cited_urls if url not in valid_urls]

    invalid = invalid_markers + invalid_urls

    verified_citations = [
        RetrievedDocument(
            id=doc.get("id", ""),
            content=doc["content"],
            url=doc["metadata"]["url"],
            title=doc["metadata"].get("title", ""),
            relevance=doc.get("relevance", 0.0),
        )
        for index, doc in enumerate(evidence, start=1)
        if index in verified_indices or doc["metadata"]["url"] in cited_urls
    ]

    return CitationValidationResult(
        valid=not invalid,
        verified_citations=verified_citations,
        invalid_citation_markers=invalid,
    )
