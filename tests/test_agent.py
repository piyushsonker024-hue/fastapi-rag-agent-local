import itertools

import pytest

import src.agent as agent
from src.agent import DocsAgent, evaluate_evidence_llm
from src.config import Settings


class FakeOllamaClient:
    """Mocks the Ollama client so agent tests never touch a real model/network."""

    def __init__(self, respond):
        self._respond = respond
        self.calls: list[list[dict]] = []

    def chat(self, model, messages, stream=False):
        self.calls.append(messages)
        content = self._respond(messages)
        if stream:
            return iter([{"message": {"content": content}}])
        return {"message": {"content": content}}


def make_result(id_: str, content: str, url: str, relevance: float) -> dict:
    return {
        "id": id_,
        "content": content,
        "metadata": {"url": url, "title": "Doc"},
        "relevance": relevance,
    }


def build_agent(monkeypatch, search_results_sequence, respond, **settings_overrides):
    settings = Settings(
        **{
            "max_agent_iterations": 3,
            "min_relevance_score": 0.5,
            "min_evidence_chunks": 2,
            "answer_cache_max_size": 32,
            "answer_cache_ttl_seconds": 60,
            "max_citation_regeneration_attempts": 1,
            **settings_overrides,
        }
    )

    call_iter = iter(search_results_sequence)

    def fake_search_docs(query, top_k):
        return next(call_iter)

    monkeypatch.setattr(agent, "search_docs", fake_search_docs)

    client = FakeOllamaClient(respond)
    docs_agent = DocsAgent(settings=settings, client=client)
    return docs_agent, client


def is_rewrite_prompt(messages) -> bool:
    return "rewritten search query" in messages[-1]["content"].lower()


def is_direct_answer_prompt(messages) -> bool:
    return any("friendly FastAPI documentation assistant" in m["content"] for m in messages)


# --- simple question -----------------------------------------------------------------


def test_simple_question_answers_in_one_iteration(monkeypatch):
    results = [
        make_result("1", "Use @app.post()", "https://fastapi.tiangolo.com/tutorial/first-steps/", 0.9),
        make_result("2", "more POST detail", "https://fastapi.tiangolo.com/tutorial/body/", 0.8),
    ]
    docs_agent, client = build_agent(
        monkeypatch, [results], respond=lambda m: "Use @app.post() to declare a POST endpoint [1]."
    )

    result = docs_agent.run("How do I create a POST endpoint in FastAPI?")

    assert result.metadata["agent_iterations"] == 1
    assert result.metadata["evidence_sufficient"] is True
    assert result.metadata["query_rewrites"] == 0
    assert result.sources[0].url == "https://fastapi.tiangolo.com/tutorial/first-steps/"
    assert not any(is_rewrite_prompt(call) for call in client.calls)


# --- ambiguous question / query rewriting / multiple iterations ----------------------


def test_ambiguous_question_triggers_rewrite_then_succeeds(monkeypatch):
    low_relevance = [make_result("1", "irrelevant", "https://example.com/a/", 0.1)]
    high_relevance = [
        make_result("2", "OAuth2 JWT security tutorial", "https://fastapi.tiangolo.com/tutorial/security/", 0.9),
        make_result("3", "more security detail", "https://fastapi.tiangolo.com/tutorial/security/first-steps/", 0.8),
    ]

    def respond(messages):
        if is_rewrite_prompt(messages):
            return "FastAPI OAuth2 authentication JWT security"
        return "Set up OAuth2 with JWT tokens [1]."

    docs_agent, client = build_agent(monkeypatch, [low_relevance, high_relevance], respond=respond)

    result = docs_agent.run("auth?")

    assert result.metadata["agent_iterations"] == 2
    assert result.metadata["query_rewrites"] == 1
    assert result.metadata["evidence_sufficient"] is True
    assert result.metadata["final_query"] == "FastAPI OAuth2 authentication JWT security"
    assert sum(1 for call in client.calls if is_rewrite_prompt(call)) == 1


# --- failed retrieval / max iteration limit --------------------------------------------


def test_failed_retrieval_stops_at_max_iterations(monkeypatch):
    rewrites = itertools.count(2)

    def respond(messages):
        if is_rewrite_prompt(messages):
            return f"rewritten query {next(rewrites)}"
        return "The documentation provided does not contain enough information."

    docs_agent, client = build_agent(monkeypatch, [[], [], []], respond=respond, max_agent_iterations=3)

    result = docs_agent.run("something totally unindexed")

    assert result.metadata["agent_iterations"] == 3
    assert result.metadata["evidence_sufficient"] is False
    assert result.sources == []
    # Rewrite is only called between iterations (2 times for 3 iterations), never after the last.
    assert sum(1 for call in client.calls if is_rewrite_prompt(call)) == 2


def test_evidence_sufficient_on_first_try_skips_rewrite(monkeypatch):
    results = [
        make_result("1", "content a", "https://a.com/", 0.9),
        make_result("2", "content b", "https://b.com/", 0.8),
    ]
    docs_agent, client = build_agent(monkeypatch, [results], respond=lambda m: "Answer [1].")

    result = docs_agent.run("a clear, well-matched question")

    assert result.metadata["agent_iterations"] == 1
    assert not any(is_rewrite_prompt(call) for call in client.calls)


# --- conversational / no-retrieval path ------------------------------------------------


def test_greeting_skips_retrieval_entirely(monkeypatch):
    def never_called(query, top_k):
        raise AssertionError("search_docs should not be called for a greeting")

    monkeypatch.setattr(agent, "search_docs", never_called)
    client = FakeOllamaClient(respond=lambda m: "Hi there!")
    docs_agent = DocsAgent(settings=Settings(), client=client)

    result = docs_agent.run("hi")

    assert result.answer == "Hi there!"
    assert result.sources == []
    assert result.metadata["retrieval_count"] == 0


# --- caching -----------------------------------------------------------------------------


def test_repeated_question_hits_cache_and_skips_retrieval(monkeypatch):
    results = [make_result("1", "content", "https://a.com/", 0.9)]
    docs_agent, client = build_agent(
        monkeypatch, [results], respond=lambda m: "Answer [1].", min_evidence_chunks=1
    )

    first = docs_agent.run("cacheable question")
    assert first.metadata["cache_hit"] is False

    second = docs_agent.run("cacheable question")
    assert second.metadata["cache_hit"] is True
    assert second.answer == first.answer


# --- citation regeneration -------------------------------------------------------------


def test_invalid_citation_triggers_regeneration(monkeypatch):
    results = [
        make_result("1", "content a", "https://a.com/", 0.9),
        make_result("2", "content b", "https://b.com/", 0.8),
    ]

    def respond(messages):
        if is_rewrite_prompt(messages):
            return "irrelevant"
        if any("Regenerate the answer" in m["content"] for m in messages):
            return "Corrected answer [1]."
        return "Answer citing a source that was never retrieved [9]."

    docs_agent, client = build_agent(monkeypatch, [results], respond=respond, max_citation_regeneration_attempts=1)

    result = docs_agent.run("a question")

    assert result.answer == "Corrected answer [1]."
    assert result.sources[0].url == "https://a.com/"


def test_citation_regeneration_gives_up_after_max_attempts(monkeypatch):
    results = [make_result("1", "content a", "https://a.com/", 0.9)]
    docs_agent, client = build_agent(
        monkeypatch,
        [results],
        respond=lambda m: "Always cites something bogus [9].",
        max_citation_regeneration_attempts=1,
        min_evidence_chunks=1,
    )

    result = docs_agent.run("a question")

    # No verified citation could be produced - falls back to a safe caveat + all evidence sources.
    assert result.sources
    assert result.sources[0].url == "https://a.com/"


# --- malformed LLM structured output (evidence judge) -----------------------------------


def test_evaluate_evidence_llm_returns_none_on_malformed_output():
    client = FakeOllamaClient(respond=lambda m: "this is not json at all")
    results = [make_result("1", "content", "https://a.com/", 0.9)]

    evaluation = evaluate_evidence_llm("question", results, client, model="fake")

    assert evaluation is None


def test_check_evidence_falls_back_when_llm_judge_is_malformed(monkeypatch):
    results = [
        make_result("1", "content a", "https://a.com/", 0.9),
        make_result("2", "content b", "https://b.com/", 0.8),
    ]
    client = FakeOllamaClient(respond=lambda m: "not valid json")
    settings = Settings(evidence_llm_judge=True, min_relevance_score=0.5, min_evidence_chunks=2)

    evaluation = agent.check_evidence("question", results, settings, client)

    # Malformed LLM output must not crash the loop or corrupt deterministic evaluation.
    assert evaluation.sufficient is True


# --- rewrite_query fallback --------------------------------------------------------------


def test_rewrite_query_falls_back_to_original_on_exception():
    class RaisingClient:
        def chat(self, model, messages, stream=False):
            raise RuntimeError("ollama unreachable")

    result = agent.rewrite_query("auth?", RaisingClient(), model="fake")

    assert result == "auth?"


def test_rewrite_query_strips_and_returns_single_line():
    client = FakeOllamaClient(respond=lambda m: '"FastAPI OAuth2 security"\nExtra ignored line')

    result = agent.rewrite_query("auth?", client, model="fake")

    assert result == "FastAPI OAuth2 security"
