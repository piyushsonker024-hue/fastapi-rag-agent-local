import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.agent import AgentResult
from src.rag import Source


class FakeAgent:
    def __init__(self, result=None, stream_chunks=None, raise_on_run=None):
        self._result = result
        self._stream_chunks = stream_chunks or []
        self._raise_on_run = raise_on_run
        self.run_calls: list[tuple[str, str | None]] = []
        self.stream_calls: list[tuple[str, str | None]] = []

    def run(self, question, session_id=None):
        self.run_calls.append((question, session_id))
        if self._raise_on_run is not None:
            raise self._raise_on_run
        return self._result

    def stream(self, question, session_id=None):
        self.stream_calls.append((question, session_id))
        yield from self._stream_chunks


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


def test_ask_returns_answer_sources_and_metadata(client, monkeypatch):
    fake_result = AgentResult(
        answer="Use @app.get() to create a GET endpoint [1].",
        sources=[Source(title="First Steps", url="https://fastapi.tiangolo.com/tutorial/first-steps/", relevance=0.9)],
        metadata={"agent_iterations": 1, "retrieval_count": 3, "cache_hit": False},
    )
    monkeypatch.setattr(api_module, "get_agent", lambda: FakeAgent(result=fake_result))

    response = client.post("/ask", json={"question": "How do I create a GET endpoint?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == fake_result.answer
    assert body["sources"][0]["url"] == fake_result.sources[0].url
    assert body["metadata"]["agent_iterations"] == 1
    assert body["metadata"]["retrieval_count"] == 3


def test_ask_passes_session_id_through_to_agent(client, monkeypatch):
    fake_result = AgentResult(answer="ok", sources=[], metadata={})
    fake_agent = FakeAgent(result=fake_result)
    monkeypatch.setattr(api_module, "get_agent", lambda: fake_agent)

    client.post("/ask", json={"question": "hi", "session_id": "session-123"})

    assert fake_agent.run_calls == [("hi", "session-123")]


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
    monkeypatch.setattr(api_module, "get_agent", lambda: FakeAgent(raise_on_run=RuntimeError("ollama unreachable")))

    response = client.post("/ask", json={"question": "Anything?"})

    assert response.status_code == 502


def test_ask_returns_400_on_value_error(client, monkeypatch):
    monkeypatch.setattr(api_module, "get_agent", lambda: FakeAgent(raise_on_run=ValueError("bad input")))

    response = client.post("/ask", json={"question": "Anything?"})

    assert response.status_code == 400


def test_ask_is_rate_limited_after_max_requests(client, monkeypatch):
    monkeypatch.setattr(api_module, "_rate_limiter", api_module.RateLimiter(max_requests=2, window_seconds=60))
    monkeypatch.setattr(
        api_module, "get_agent", lambda: FakeAgent(result=AgentResult(answer="ok", sources=[], metadata={}))
    )

    for _ in range(2):
        response = client.post("/ask", json={"question": "hi"})
        assert response.status_code == 200

    limited = client.post("/ask", json={"question": "hi"})
    assert limited.status_code == 429


# --- streaming endpoint ------------------------------------------------------------------


def test_ask_stream_returns_concatenated_chunks(client, monkeypatch):
    fake_agent = FakeAgent(stream_chunks=["Use ", "@app.get() ", "for GET endpoints."])
    monkeypatch.setattr(api_module, "get_agent", lambda: fake_agent)

    response = client.post("/ask/stream", json={"question": "How do I create a GET endpoint?"})

    assert response.status_code == 200
    assert response.text == "Use @app.get() for GET endpoints."


def test_ask_stream_rejects_empty_question(client):
    response = client.post("/ask/stream", json={"question": ""})
    assert response.status_code == 422


def test_ask_stream_rejects_whitespace_only_question(client):
    response = client.post("/ask/stream", json={"question": "   "})
    assert response.status_code == 400


def test_ask_stream_is_rate_limited_after_max_requests(client, monkeypatch):
    monkeypatch.setattr(api_module, "_rate_limiter", api_module.RateLimiter(max_requests=1, window_seconds=60))
    monkeypatch.setattr(api_module, "get_agent", lambda: FakeAgent(stream_chunks=["ok"]))

    first = client.post("/ask/stream", json={"question": "hi"})
    assert first.status_code == 200

    limited = client.post("/ask/stream", json={"question": "hi"})
    assert limited.status_code == 429


def test_ask_is_still_the_default_non_streaming_endpoint(client, monkeypatch):
    """Backward compatibility: /ask must keep returning a single JSON body."""
    fake_result = AgentResult(answer="ok", sources=[], metadata={})
    monkeypatch.setattr(api_module, "get_agent", lambda: FakeAgent(result=fake_result))

    response = client.post("/ask", json={"question": "hi"})

    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["answer"] == "ok"
