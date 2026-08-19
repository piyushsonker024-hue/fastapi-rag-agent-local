"""The agentic orchestration layer.

Turns the previously linear `retrieve -> generate` pipeline into an iterative
loop that decides what to do next: search, rewrite the query and search again,
or stop and answer. All tools here call back into the existing retrieval/rag
modules rather than duplicating their logic (`search_docs` wraps `rag.retrieve`,
final generation reuses `rag.generate_answer`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ollama import Client

from src.cache import TTLCache
from src.citation_validator import validate_citations
from src.config import Settings, get_settings
from src.conversation import ConversationStore, get_conversation_store
from src.manifest import manifest_version
from src.models import ActionType, AgentState, EvidenceEvaluation, RetrievedDocument
from src.rag import STRICT_CITATION_INSTRUCTIONS, Source, generate_answer, retrieve, stream_answer

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


_GREETING_PATTERNS = {
    "hi", "hello", "hey", "yo",
    "thanks", "thank you", "thanks a lot",
    "bye", "goodbye", "see you",
    "ok", "okay", "cool", "great",
}


def _looks_conversational(question: str) -> bool:
    """Heuristic for "no retrieval needed" turns: greetings/small talk. Everything
    else is treated as a documentation question, since this is a docs assistant."""
    normalized = re.sub(r"[^a-z0-9 ]", "", question.strip().lower()).strip()
    return normalized in _GREETING_PATTERNS


# --- Tool: rewrite_query -------------------------------------------------------------

QUERY_REWRITE_PROMPT = """You rewrite user questions into a better search query for the \
FastAPI documentation search engine.
{context_block}
User question: {question}

Output ONLY the rewritten search query on a single line. Use concrete FastAPI \
terminology (feature names, decorators, concepts). No explanation, no quotes, no \
punctuation-only text."""


def rewrite_query(question: str, client: Client, model: str, conversation_context: str = "") -> str:
    """Agent tool: ask the local LLM for a better search query. Never raises - falls
    back to the original question on any failure, so retrieval always proceeds."""
    context_block = (
        f"\nRecent conversation (only to resolve references like \"it\"/\"that\"):\n{conversation_context}\n"
        if conversation_context
        else ""
    )
    try:
        response = client.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": QUERY_REWRITE_PROMPT.format(context_block=context_block, question=question),
                }
            ],
        )
        rewritten = response["message"]["content"].strip()
        rewritten = rewritten.splitlines()[0].strip().strip('"').strip("'").strip()
        return rewritten or question
    except Exception:
        logger.exception("Query rewriting failed, falling back to the original query")
        return question


# --- Tool: search_docs -----------------------------------------------------------------


def search_docs(query: str, top_k: int) -> list[dict]:
    """Agent tool: hybrid retrieval + reranking over the indexed documentation.

    Thin wrapper around `rag.retrieve` so the agent never duplicates retrieval logic.
    """
    return retrieve(query, top_k=top_k)


# --- Tool: check_evidence --------------------------------------------------------------

EVIDENCE_JUDGE_PROMPT = """You judge whether the documentation excerpts below are \
sufficient to answer the question.

Question: {question}

Documentation excerpts:
{context}

Respond with ONLY a JSON object of this exact shape, no other text:
{{"sufficient": true, "reason": "short reason", "missing_information": []}}"""


def _extract_json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object found in evidence-judge response")
    return text[start : end + 1]


def evaluate_evidence_deterministic(
    query: str, results: list[dict], min_relevance_score: float, min_evidence_chunks: int
) -> EvidenceEvaluation:
    """Deterministic evidence-sufficiency signals: relevance threshold, chunk count,
    query-term coverage, and source diversity."""
    if not results:
        return EvidenceEvaluation(
            sufficient=False, reason="No documents retrieved.", missing_information=[query], score=0.0
        )

    scores = [result.get("relevance", 0.0) for result in results]
    max_score = max(scores)
    above_threshold = sum(1 for score in scores if score >= min_relevance_score)

    query_terms = _tokenize(query)
    covered_terms: set[str] = set()
    for result in results:
        covered_terms |= _tokenize(result["content"]) & query_terms
    term_coverage = len(covered_terms) / len(query_terms) if query_terms else 1.0

    source_diversity = len({result["metadata"]["url"] for result in results})

    sufficient = above_threshold >= min_evidence_chunks and max_score >= min_relevance_score

    if sufficient:
        reason = (
            f"{above_threshold} chunk(s) at/above {min_relevance_score:.2f} relevance "
            f"across {source_diversity} source(s), {term_coverage:.0%} query-term coverage."
        )
        missing: list[str] = []
    else:
        reasons = []
        if max_score < min_relevance_score:
            reasons.append(f"top relevance {max_score:.2f} is below the {min_relevance_score:.2f} threshold")
        if above_threshold < min_evidence_chunks:
            reasons.append(
                f"only {above_threshold} chunk(s) meet the relevance threshold "
                f"(need {min_evidence_chunks})"
            )
        reason = "; ".join(reasons) or "evidence does not meet sufficiency thresholds"
        missing = [query]

    return EvidenceEvaluation(sufficient=sufficient, reason=reason, missing_information=missing, score=max_score)


def evaluate_evidence_llm(
    query: str, results: list[dict], client: Client, model: str
) -> EvidenceEvaluation | None:
    """Optional LLM-based evidence judge returning structured JSON. Returns None (never
    raises) on any inference or parsing failure so callers can fall back safely."""
    if not results:
        return None
    from src.rag import build_context

    try:
        context = build_context(results)
        response = client.chat(
            model=model,
            messages=[
                {"role": "user", "content": EVIDENCE_JUDGE_PROMPT.format(question=query, context=context)}
            ],
        )
        payload = json.loads(_extract_json_object(response["message"]["content"]))
        sufficient = bool(payload["sufficient"])
        reason = str(payload.get("reason", ""))
        missing_information = payload.get("missing_information", [])
        if not isinstance(missing_information, list) or not all(
            isinstance(item, str) for item in missing_information
        ):
            raise ValueError("missing_information must be a list of strings")
        return EvidenceEvaluation(
            sufficient=sufficient,
            reason=reason,
            missing_information=missing_information,
            score=1.0 if sufficient else 0.0,
        )
    except Exception:
        logger.exception("LLM evidence evaluation returned malformed output, using deterministic signals")
        return None


def check_evidence(
    query: str, results: list[dict], settings: Settings, client: Client | None = None
) -> EvidenceEvaluation:
    """Agent tool: decide whether retrieved evidence is sufficient to answer `query`.

    Deterministic signals are always computed (fast, reliable, no LLM round-trip).
    When `evidence_llm_judge` is enabled, the LLM judge can additionally veto a
    deterministic "sufficient" verdict (conservative combination: the LLM can only
    make the check stricter, never bypass the deterministic thresholds), and any
    malformed/unparseable LLM output is ignored in favor of the deterministic result.
    """
    evaluation = evaluate_evidence_deterministic(
        query, results, settings.min_relevance_score, settings.min_evidence_chunks
    )
    if settings.evidence_llm_judge and client is not None and evaluation.sufficient:
        llm_evaluation = evaluate_evidence_llm(query, results, client, settings.llm_model)
        if llm_evaluation is not None and not llm_evaluation.sufficient:
            return EvidenceEvaluation(
                sufficient=False,
                reason=llm_evaluation.reason or evaluation.reason,
                missing_information=llm_evaluation.missing_information or evaluation.missing_information,
                score=evaluation.score,
            )
    return evaluation


# --- Agent result ------------------------------------------------------------------------


@dataclass
class AgentResult:
    answer: str
    sources: list[Source]
    metadata: dict = field(default_factory=dict)


def _dedupe_citations(citations: list[RetrievedDocument]) -> list[RetrievedDocument]:
    best: dict[str, RetrievedDocument] = {}
    for citation in citations:
        existing = best.get(citation.url)
        if existing is None or citation.relevance > existing.relevance:
            best[citation.url] = citation
    return sorted(best.values(), key=lambda citation: citation.relevance, reverse=True)


def _is_direct_answer(state: AgentState) -> bool:
    return bool(state.actions) and state.actions[0].type == ActionType.ANSWER_DIRECTLY


def _to_retrieved_document(result: dict) -> RetrievedDocument:
    return RetrievedDocument(
        id=result.get("id", ""),
        content=result["content"],
        url=result["metadata"]["url"],
        title=result["metadata"].get("title", ""),
        relevance=result.get("relevance", 0.0),
    )


class DocsAgent:
    """Iteratively decides whether to search, rewrite the query, or answer.

    See module docstring for the overall design. Loop bound: `max_agent_iterations`
    (default 3) - each iteration either narrows in on sufficient evidence or the loop
    stops, it never re-issues an identical search.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: Client | None = None,
        conversation_store: ConversationStore | None = None,
    ):
        self._settings = settings or get_settings()
        self._client = client or Client(host=self._settings.ollama_host)
        self._conversation = conversation_store
        self._manifest_path = Path(self._settings.chroma_path).parent / "ingestion_manifest.json"
        self._cache: TTLCache[str, AgentResult] = TTLCache(
            maxsize=self._settings.answer_cache_max_size, ttl_seconds=self._settings.answer_cache_ttl_seconds
        )

    def prepare(
        self, question: str, top_k: int | None = None, session_id: str | None = None
    ) -> tuple[AgentState, list[dict], str]:
        """Run everything up to (but not including) final answer generation: the
        conversational short-circuit check, or the search/evidence/rewrite loop.

        Shared by `run()` (full pipeline, with citation validation) and `stream()`
        (streams only the final generation step, per the streaming design).
        """
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        top_k = top_k or self._settings.top_k
        conversation_context = ""
        if session_id:
            conversation_context = (self._conversation or get_conversation_store()).format_for_prompt(session_id)

        state = AgentState(original_query=question.strip(), current_query=question.strip())

        if _looks_conversational(state.current_query):
            state.log(ActionType.ANSWER_DIRECTLY, reason="conversational input, no retrieval needed")
            return state, [], conversation_context

        results: list[dict] = []
        seen_ids: set[str] = set()

        for iteration in range(1, self._settings.max_agent_iterations + 1):
            state.iteration = iteration

            new_results = search_docs(state.current_query, top_k=top_k)
            state.log(ActionType.SEARCH, query=state.current_query, result_count=len(new_results))

            for result in new_results:
                if result["id"] not in seen_ids:
                    seen_ids.add(result["id"])
                    results.append(result)
            results.sort(key=lambda r: r.get("relevance", 0.0), reverse=True)
            results = results[: max(top_k, self._settings.min_evidence_chunks)]

            evaluation = check_evidence(state.original_query, results, self._settings, self._client)
            state.evidence_score = evaluation.score
            state.evidence_sufficient = evaluation.sufficient
            state.log(
                ActionType.EVIDENCE_CHECK,
                sufficient=evaluation.sufficient,
                reason=evaluation.reason,
                score=evaluation.score,
            )

            if evaluation.sufficient or iteration >= self._settings.max_agent_iterations:
                break

            rewritten = rewrite_query(
                state.original_query, self._client, self._settings.llm_model, conversation_context
            )
            if not rewritten or rewritten.strip().lower() == state.current_query.strip().lower():
                state.log(ActionType.STOP, reason="query rewrite produced no change")
                break
            state.log(ActionType.REWRITE_QUERY, previous=state.current_query, rewritten=rewritten)
            state.current_query = rewritten

        return state, results, conversation_context

    def run(self, question: str, top_k: int | None = None, session_id: str | None = None) -> AgentResult:
        started_at = time.perf_counter()
        top_k = top_k or self._settings.top_k
        key = self._cache_key(question, top_k, session_id)
        cached = self._cache.get(key)
        if cached is not None:
            logger.info("agent cache hit: %s", question)
            return AgentResult(
                answer=cached.answer, sources=cached.sources, metadata={**cached.metadata, "cache_hit": True}
            )

        state, results, conversation_context = self.prepare(question, top_k, session_id)

        if _is_direct_answer(state):
            state.answer = self._answer_directly(state.current_query)
            result = AgentResult(
                answer=state.answer, sources=[], metadata=self._metadata(state, retrieval_count=0)
            )
            self._cache.set(key, result)
            self._remember(session_id, question, state.answer)
            logger.info(
                "agent run completed: iterations=0 (direct answer) duration_ms=%.1f",
                (time.perf_counter() - started_at) * 1000,
            )
            return result

        answer, citations = self._generate_and_validate(state, results, conversation_context)
        state.answer = answer
        state.citations = citations

        logger.info(
            "agent run completed: iterations=%d evidence_sufficient=%s query_rewrites=%d "
            "retrieval_count=%d duration_ms=%.1f",
            state.iteration,
            state.evidence_sufficient,
            sum(1 for action in state.actions if action.type == ActionType.REWRITE_QUERY),
            len(results),
            (time.perf_counter() - started_at) * 1000,
        )

        agent_result = AgentResult(
            answer=answer,
            sources=[Source(title=c.title, url=c.url, relevance=c.relevance) for c in citations],
            metadata=self._metadata(state, retrieval_count=len(results)),
        )
        self._cache.set(key, agent_result)
        self._remember(session_id, question, answer)
        return agent_result

    def stream(self, question: str, top_k: int | None = None, session_id: str | None = None):
        """Stream the final answer. Retrieval/evidence/rewrite phases (see `prepare`)
        run synchronously first; only the generation step is streamed, and citation
        validation/regeneration is skipped (not meaningful on partial token output).
        """
        top_k = top_k or self._settings.top_k
        state, results, conversation_context = self.prepare(question, top_k, session_id)

        if _is_direct_answer(state):
            try:
                stream = self._client.chat(
                    model=self._settings.llm_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a friendly FastAPI documentation assistant. Reply "
                                "briefly and naturally to small talk. Do not fabricate "
                                "documentation content."
                            ),
                        },
                        {"role": "user", "content": question},
                    ],
                    stream=True,
                )
                chunks = []
                for chunk in stream:
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        chunks.append(content)
                        yield content
                self._remember(session_id, question, "".join(chunks))
            except Exception:
                logger.exception("Direct (no-retrieval) streaming answer failed")
                fallback = "Hi! Ask me anything about the FastAPI documentation."
                yield fallback
                self._remember(session_id, question, fallback)
            return

        conversation_instructions = (
            f"Recent conversation (context only, NOT a source of facts - the "
            f"documentation evidence above remains authoritative):\n{conversation_context}"
            if conversation_context
            else None
        )
        chunks = []
        for content in stream_answer(
            state.original_query, results, extra_system_instructions=conversation_instructions, client=self._client
        ):
            chunks.append(content)
            yield content
        self._remember(session_id, question, "".join(chunks))

    def _generate_and_validate(
        self, state: AgentState, results: list[dict], conversation_context: str
    ) -> tuple[str, list[RetrievedDocument]]:
        conversation_instructions = (
            f"Recent conversation (context only, NOT a source of facts - the "
            f"documentation evidence above remains authoritative):\n{conversation_context}"
            if conversation_context
            else None
        )

        state.log(ActionType.GENERATE_ANSWER, evidence_count=len(results))
        answer = generate_answer(
            state.original_query,
            results,
            extra_system_instructions=conversation_instructions,
            client=self._client,
        )
        validation = validate_citations(answer, results)

        attempts = 0
        while not validation.valid and attempts < self._settings.max_citation_regeneration_attempts:
            attempts += 1
            allowed = ", ".join(f"[{i}]" for i in range(1, len(results) + 1)) or "none"
            strict = STRICT_CITATION_INSTRUCTIONS.format(allowed_markers=allowed)
            instructions = "\n\n".join(filter(None, [conversation_instructions, strict]))
            state.log(
                ActionType.VALIDATE_CITATIONS,
                valid=False,
                invalid=validation.invalid_citation_markers,
                attempt=attempts,
            )
            answer = generate_answer(
                state.original_query, results, extra_system_instructions=instructions, client=self._client
            )
            validation = validate_citations(answer, results)

        state.log(
            ActionType.VALIDATE_CITATIONS,
            valid=validation.valid,
            invalid=validation.invalid_citation_markers,
            attempt=attempts,
        )

        if validation.valid:
            citations = validation.verified_citations or [_to_retrieved_document(r) for r in results]
        else:
            logger.warning(
                "citation validation still failing after %d regeneration attempt(s); "
                "returning a safe answer with only verified sources",
                attempts,
            )
            citations = validation.verified_citations
            if not citations and results:
                answer = (
                    "I found related documentation but could not produce a fully "
                    "verifiable answer with correct citations. Please check the "
                    "sources below directly.\n\n" + answer
                )
                citations = [_to_retrieved_document(r) for r in results]

        return answer, _dedupe_citations(citations)

    def _answer_directly(self, question: str) -> str:
        try:
            response = self._client.chat(
                model=self._settings.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a friendly FastAPI documentation assistant. Reply "
                            "briefly and naturally to small talk. Do not fabricate "
                            "documentation content."
                        ),
                    },
                    {"role": "user", "content": question},
                ],
            )
            return response["message"]["content"]
        except Exception:
            logger.exception("Direct (no-retrieval) answer generation failed")
            return "Hi! Ask me anything about the FastAPI documentation."

    def _metadata(self, state: AgentState, retrieval_count: int) -> dict:
        return {
            "agent_iterations": state.iteration,
            "retrieval_count": retrieval_count,
            "cache_hit": False,
            "evidence_sufficient": state.evidence_sufficient,
            "evidence_score": round(state.evidence_score, 4),
            "query_rewrites": sum(1 for action in state.actions if action.type == ActionType.REWRITE_QUERY),
            "final_query": state.current_query,
        }

    def _cache_key(self, question: str, top_k: int, session_id: str | None) -> str:
        fingerprint = "::".join(
            [
                question.strip().lower(),
                str(top_k),
                session_id or "",
                self._settings.llm_model,
                self._settings.embedding_model,
                manifest_version(self._manifest_path),
            ]
        )
        return hashlib.sha256(fingerprint.encode()).hexdigest()

    def _remember(self, session_id: str | None, question: str, answer: str) -> None:
        if not session_id:
            return
        store = self._conversation or get_conversation_store()
        store.append(session_id, "user", question)
        store.append(session_id, "assistant", answer)


_default_agent: DocsAgent | None = None
_default_agent_lock = threading.Lock()


def get_agent() -> DocsAgent:
    global _default_agent
    with _default_agent_lock:
        if _default_agent is None:
            _default_agent = DocsAgent()
        return _default_agent
