import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.embeddings import embed_text
from src.vector_store import search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


def load_dataset() -> list[dict]:
    with open(DATASET_PATH) as f:
        return json.load(f)


def evaluate_question(question: str, expected_sources: list[str], top_k: int) -> tuple[bool, float]:
    query_embedding = embed_text(question)
    results = search(query_embedding, top_k=top_k)
    retrieved_urls = [result["metadata"]["url"] for result in results]

    hit = any(url in retrieved_urls for url in expected_sources)

    reciprocal_rank = 0.0
    for rank, url in enumerate(retrieved_urls, start=1):
        if url in expected_sources:
            reciprocal_rank = 1.0 / rank
            break

    return hit, reciprocal_rank


def main() -> None:
    settings = get_settings()
    dataset = load_dataset()

    hits = 0
    reciprocal_ranks: list[float] = []

    for item in dataset:
        hit, reciprocal_rank = evaluate_question(
            item["question"], item["expected_sources"], settings.top_k
        )
        hits += int(hit)
        reciprocal_ranks.append(reciprocal_rank)
        status = "HIT " if hit else "MISS"
        logger.info("[%s] rr=%.3f  %s", status, reciprocal_rank, item["question"])

    n = len(dataset)
    hit_at_k = hits / n if n else 0.0
    mrr = sum(reciprocal_ranks) / n if n else 0.0

    print()
    print(f"Evaluated {n} questions at top_k={settings.top_k}")
    print(f"Hit@{settings.top_k}: {hit_at_k:.3f} ({hits}/{n})")
    print(f"MRR: {mrr:.3f}")


if __name__ == "__main__":
    main()
