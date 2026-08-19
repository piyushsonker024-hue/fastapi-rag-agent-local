"""Evaluation harness.

Default mode (no flags) only exercises retrieval - no LLM calls required - and
reports Hit@1/@3/@5, MRR, and nDCG, exactly like before but with the finer-grained
Hit@K breakdown.

`--with-answers` additionally runs the full agent for each question (requires a
running Ollama) and reports answer/citation/system metrics. `--judge` turns on an
optional local LLM-as-judge pass for answer relevance/faithfulness - it is never
required and the script still runs fully without it.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import DocsAgent
from src.config import get_settings
from src.rag import retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
HIT_AT_K_VALUES = (1, 3, 5)

JUDGE_PROMPT = """Rate the ANSWER against the QUESTION and the DOCUMENTATION CONTEXT \
it was supposed to be grounded in, on a 0-10 scale for each dimension.

QUESTION: {question}

DOCUMENTATION CONTEXT:
{context}

ANSWER:
{answer}

Respond with ONLY a JSON object of this exact shape, no other text:
{{"relevance": 0, "faithfulness": 0, "groundedness": 0}}"""


def load_dataset() -> list[dict]:
    with open(DATASET_PATH) as f:
        return json.load(f)


# --- retrieval metrics -----------------------------------------------------------------


def _dcg(relevances: list[int]) -> float:
    import math

    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances, start=1))


def evaluate_retrieval(question: str, expected_sources: list[str], top_k: int) -> dict:
    results = retrieve(question, top_k=top_k)
    retrieved_urls = [result["metadata"]["url"] for result in results]

    hit_at = {k: any(url in expected_sources for url in retrieved_urls[:k]) for k in HIT_AT_K_VALUES}

    reciprocal_rank = 0.0
    for rank, url in enumerate(retrieved_urls, start=1):
        if url in expected_sources:
            reciprocal_rank = 1.0 / rank
            break

    relevances = [1 if url in expected_sources else 0 for url in retrieved_urls]
    ideal = sorted(relevances, reverse=True)
    dcg = _dcg(relevances)
    idcg = _dcg(ideal)
    ndcg = (dcg / idcg) if idcg else 0.0

    return {
        "hit_at": hit_at,
        "reciprocal_rank": reciprocal_rank,
        "ndcg": ndcg,
        "retrieved_urls": retrieved_urls,
        "results": results,
    }


# --- answer / citation / system metrics (require a running agent) -----------------------


def evaluate_answer(question: str, expected_sources: list[str], agent: DocsAgent, judge_client=None) -> dict:
    started = time.perf_counter()
    result = agent.run(question)
    total_latency = time.perf_counter() - started

    # Citation validity is already enforced inside the agent (see citation_validator);
    # here we compute coverage/precision against the eval dataset's expected sources.
    cited_urls = {source.url for source in result.sources}
    expected_set = set(expected_sources)
    citation_coverage = len(cited_urls & expected_set) / len(expected_set) if expected_set else None
    context_precision = len(cited_urls & expected_set) / len(cited_urls) if cited_urls else 0.0

    metrics = {
        "total_latency_s": round(total_latency, 3),
        "agent_iterations": result.metadata.get("agent_iterations"),
        "retrieval_count": result.metadata.get("retrieval_count"),
        "cache_hit": result.metadata.get("cache_hit"),
        "citation_coverage": citation_coverage,
        "context_precision": round(context_precision, 3),
        "answer": result.answer,
    }

    if judge_client is not None:
        metrics["judge"] = _judge_answer(question, result, judge_client)

    return metrics


def _judge_answer(question: str, agent_result, judge_client) -> dict | None:
    from src.rag import build_context, get_settings as _get_settings

    settings = _get_settings()
    try:
        context = build_context(
            [{"metadata": {"url": s.url}, "content": ""} for s in agent_result.sources]
        )
        response = judge_client.chat(
            model=settings.llm_model,
            messages=[
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(question=question, context=context, answer=agent_result.answer),
                }
            ],
        )
        content = response["message"]["content"]
        start, end = content.find("{"), content.rfind("}")
        payload = json.loads(content[start : end + 1])
        return {k: float(payload[k]) for k in ("relevance", "faithfulness", "groundedness") if k in payload}
    except Exception:
        logger.exception("LLM judge failed for question: %s", question)
        return None


# --- main --------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval (and optionally answer) quality.")
    parser.add_argument("--with-answers", action="store_true", help="Also run the full agent per question.")
    parser.add_argument("--judge", action="store_true", help="Use a local LLM judge (requires --with-answers).")
    args = parser.parse_args()

    settings = get_settings()
    dataset = load_dataset()

    hits_at = dict.fromkeys(HIT_AT_K_VALUES, 0)
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []

    answer_metrics: list[dict] = []
    agent = DocsAgent() if args.with_answers else None
    judge_client = None
    if args.with_answers and args.judge:
        from ollama import Client

        judge_client = Client(host=settings.ollama_host)

    for item in dataset:
        retrieval = evaluate_retrieval(item["question"], item["expected_sources"], settings.top_k)
        for k in HIT_AT_K_VALUES:
            hits_at[k] += int(retrieval["hit_at"][k])
        reciprocal_ranks.append(retrieval["reciprocal_rank"])
        ndcgs.append(retrieval["ndcg"])

        status = "HIT " if retrieval["hit_at"][settings.top_k] else "MISS"
        logger.info("[%s] rr=%.3f ndcg=%.3f  %s", status, retrieval["reciprocal_rank"], retrieval["ndcg"], item["question"])

        if agent is not None:
            answer_metrics.append(evaluate_answer(item["question"], item["expected_sources"], agent, judge_client))

    n = len(dataset)
    print()
    print(f"Evaluated {n} questions at top_k={settings.top_k}")
    print("-- Retrieval --")
    for k in HIT_AT_K_VALUES:
        print(f"Hit@{k}: {hits_at[k] / n:.3f} ({hits_at[k]}/{n})")
    print(f"MRR: {sum(reciprocal_ranks) / n:.3f}")
    print(f"nDCG: {sum(ndcgs) / n:.3f}")

    if answer_metrics:
        print()
        print("-- Answers / citations / system --")
        avg_latency = sum(m["total_latency_s"] for m in answer_metrics) / n
        avg_iterations = sum(m["agent_iterations"] or 0 for m in answer_metrics) / n
        coverage_values = [m["citation_coverage"] for m in answer_metrics if m["citation_coverage"] is not None]
        cache_hits = sum(1 for m in answer_metrics if m["cache_hit"])
        print(f"Avg total latency: {avg_latency:.2f}s")
        print(f"Avg agent iterations: {avg_iterations:.2f}")
        if coverage_values:
            print(f"Avg citation coverage: {sum(coverage_values) / len(coverage_values):.3f}")
        print(f"Avg context precision: {sum(m['context_precision'] for m in answer_metrics) / n:.3f}")
        print(f"Cache hit rate: {cache_hits / n:.3f}")

        judged = [m["judge"] for m in answer_metrics if m.get("judge")]
        if judged:
            for dimension in ("relevance", "faithfulness", "groundedness"):
                values = [j[dimension] for j in judged if dimension in j]
                if values:
                    print(f"Avg judge {dimension}: {sum(values) / len(values):.1f}/10")


if __name__ == "__main__":
    main()
