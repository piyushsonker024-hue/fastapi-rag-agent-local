import src.mcp_server as mcp_server
from src.agent import AgentResult
from src.rag import Source


class FakeAgent:
    def __init__(self, result):
        self._result = result
        self.calls = []

    def run(self, question, session_id=None):
        self.calls.append((question, session_id))
        return self._result


def test_search_docs_returns_consistent_shape(monkeypatch):
    monkeypatch.setattr(
        mcp_server,
        "retrieve",
        lambda query, top_k: [
            {
                "content": "Use @app.get()",
                "metadata": {"url": "https://fastapi.tiangolo.com/tutorial/first-steps/", "title": "First Steps"},
                "relevance": 0.9,
            }
        ],
    )

    results = mcp_server.search_docs("How do I create a GET endpoint?", top_k=3)

    assert results == [
        {
            "content": "Use @app.get()",
            "url": "https://fastapi.tiangolo.com/tutorial/first-steps/",
            "title": "First Steps",
            "relevance": 0.9,
        }
    ]


def test_ask_docs_uses_the_agent(monkeypatch):
    fake_result = AgentResult(
        answer="Use @app.get() [1].",
        sources=[Source(title="First Steps", url="https://fastapi.tiangolo.com/tutorial/first-steps/", relevance=0.9)],
        metadata={"agent_iterations": 1},
    )
    fake_agent = FakeAgent(fake_result)
    monkeypatch.setattr(mcp_server, "get_agent", lambda: fake_agent)

    result = mcp_server.ask_docs("How do I create a GET endpoint?", session_id="s1")

    assert result["answer"] == "Use @app.get() [1]."
    assert result["sources"][0]["url"] == "https://fastapi.tiangolo.com/tutorial/first-steps/"
    assert result["metadata"]["agent_iterations"] == 1
    assert fake_agent.calls == [("How do I create a GET endpoint?", "s1")]


def test_format_citations_dedupes_by_url():
    documents = [
        {"content": "a", "url": "https://a.com/", "title": "A", "relevance": 0.5},
        {"content": "b", "url": "https://a.com/", "title": "A", "relevance": 0.9},
        {"content": "c", "url": "https://b.com/", "title": "B", "relevance": 0.7},
    ]

    citations = mcp_server.format_citations(documents)

    assert len(citations) == 2
    assert citations[0]["url"] == "https://a.com/"
    assert citations[0]["relevance"] == 0.9


def test_kb_status_reports_counts_and_models(monkeypatch):
    monkeypatch.setattr(mcp_server, "count", lambda: 123)

    status = mcp_server.kb_status()

    assert status["document_count"] == 123
    assert status["collection"] == mcp_server._settings.chroma_collection
    assert "embedding_model" in status
    assert "llm_model" in status
