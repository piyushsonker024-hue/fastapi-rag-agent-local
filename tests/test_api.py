import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.rag import RagResult, Source


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_module, "count", lambda: 42)
    return TestClient(api_module.app)


def test_health_returns_status_and_counts(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["document_count"] == 42


def test_ask_returns_answer_and_sources(client, monkeypatch):
    fake_result = RagResult(
        answer="Use @app.get() to create a GET endpoint.",
        sources=[Source(title="First Steps", url="https://fastapi.tiangolo.com/tutorial/first-steps/", relevance=0.9)],
    )
    monkeypatch.setattr(api_module, "rag_ask", lambda question: fake_result)

    response = client.post("/ask", json={"question": "How do I create a GET endpoint?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == fake_result.answer
    assert body["sources"][0]["url"] == fake_result.sources[0].url


def test_ask_rejects_empty_question(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_rejects_whitespace_only_question(client):
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400


def test_ask_rejects_missing_question_field(client):
    response = client.post("/ask", json={})
    assert response.status_code == 422


def test_ask_returns_502_on_pipeline_failure(client, monkeypatch):
    def boom(question):
        raise RuntimeError("ollama unreachable")

    monkeypatch.setattr(api_module, "rag_ask", boom)

    response = client.post("/ask", json={"question": "Anything?"})

    assert response.status_code == 502


def test_ask_is_rate_limited_after_max_requests(client, monkeypatch):
    from src.rate_limiter import RateLimiter

    monkeypatch.setattr(api_module, "_rate_limiter", RateLimiter(max_requests=2, window_seconds=60))
    monkeypatch.setattr(
        api_module,
        "rag_ask",
        lambda question: RagResult(answer="ok", sources=[]),
    )

    for _ in range(2):
        response = client.post("/ask", json={"question": "hi"})
        assert response.status_code == 200

    limited = client.post("/ask", json={"question": "hi"})
    assert limited.status_code == 429
