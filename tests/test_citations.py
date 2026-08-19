from src.citation_validator import extract_cited_urls, extract_citation_markers, validate_citations

EVIDENCE = [
    {
        "id": "a",
        "content": "Use @app.get() to declare a GET endpoint.",
        "metadata": {"url": "https://fastapi.tiangolo.com/tutorial/first-steps/", "title": "First Steps"},
        "relevance": 0.9,
    },
    {
        "id": "b",
        "content": "Path parameters are declared with Python type hints.",
        "metadata": {"url": "https://fastapi.tiangolo.com/tutorial/path-params/", "title": "Path Params"},
        "relevance": 0.7,
    },
]


def test_valid_citation_marker_passes():
    answer = "Use @app.get() to create a GET endpoint [1]."
    result = validate_citations(answer, EVIDENCE)

    assert result.valid is True
    assert result.invalid_citation_markers == []
    assert result.verified_citations[0].url == EVIDENCE[0]["metadata"]["url"]


def test_valid_citation_url_passes():
    answer = f"See {EVIDENCE[1]['metadata']['url']} for details."
    result = validate_citations(answer, EVIDENCE)

    assert result.valid is True
    assert result.verified_citations[0].url == EVIDENCE[1]["metadata"]["url"]


def test_invalid_citation_marker_out_of_range_fails():
    answer = "According to the docs [5], you should use dependency injection."
    result = validate_citations(answer, EVIDENCE)

    assert result.valid is False
    assert "[5]" in result.invalid_citation_markers


def test_invalid_citation_url_not_in_evidence_fails():
    answer = "See https://fastapi.tiangolo.com/tutorial/security/ for more."
    result = validate_citations(answer, EVIDENCE)

    assert result.valid is False
    assert "https://fastapi.tiangolo.com/tutorial/security/" in result.invalid_citation_markers


def test_missing_citation_is_not_invalid():
    answer = "This is a general answer with no citations at all."
    result = validate_citations(answer, EVIDENCE)

    assert result.valid is True
    assert result.verified_citations == []


def test_extract_citation_markers_deduplicates_and_sorts():
    assert extract_citation_markers("[2] and [1] and [2] again") == [1, 2]


def test_extract_cited_urls_deduplicates():
    text = "https://a.com/x https://a.com/x https://b.com/y"
    assert extract_cited_urls(text) == ["https://a.com/x", "https://b.com/y"]
