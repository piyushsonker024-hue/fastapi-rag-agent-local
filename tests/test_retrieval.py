import importlib

import pytest

from src.chunker import Chunk
from src.config import get_settings
from src.reranker import HybridReranker


@pytest.fixture
def isolated_retrieval(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    monkeypatch.setenv("CHROMA_COLLECTION", "test_retrieval")
    get_settings.cache_clear()

    import src.vector_store as vector_store

    importlib.reload(vector_store)
    import src.retrieval.semantic as semantic

    importlib.reload(semantic)
    import src.retrieval.lexical as lexical

    importlib.reload(lexical)
    import src.retrieval.hybrid as hybrid

    importlib.reload(hybrid)

    yield vector_store, semantic, lexical, hybrid

    get_settings.cache_clear()


def make_chunk(index: int, content: str, url: str = "https://example.com/doc/") -> Chunk:
    return Chunk(content=content, url=url, title="Doc", source="example.com", chunk_index=index)


def unit_vector(dim: int, index: int) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


# --- semantic retrieval ------------------------------------------------------------


def test_semantic_search_returns_nearest_by_embedding(isolated_retrieval, monkeypatch):
    vector_store, semantic, _lexical, _hybrid = isolated_retrieval

    chunks = [make_chunk(0, "about cats"), make_chunk(1, "about dogs")]
    embeddings = [unit_vector(4, 0), unit_vector(4, 1)]
    vector_store.add_documents(chunks, embeddings)

    monkeypatch.setattr(semantic, "embed_text", lambda text: unit_vector(4, 0))

    results = semantic.semantic_search("query", top_k=1)

    assert len(results) == 1
    assert results[0]["content"] == "about cats"
    assert "id" in results[0]


# --- lexical retrieval ---------------------------------------------------------------


def test_lexical_search_ranks_by_term_overlap(isolated_retrieval):
    vector_store, _semantic, lexical, _hybrid = isolated_retrieval

    chunks = [
        make_chunk(0, "FastAPI dependency injection uses Depends"),
        make_chunk(1, "Completely unrelated cooking recipe content"),
    ]
    vector_store.add_documents(chunks, [unit_vector(4, 0), unit_vector(4, 1)])

    results = lexical.lexical_search("dependency injection Depends", top_k=2)

    assert results
    assert results[0]["content"].startswith("FastAPI dependency injection")


def test_lexical_search_empty_query_returns_nothing(isolated_retrieval):
    vector_store, _semantic, lexical, _hybrid = isolated_retrieval
    vector_store.add_documents([make_chunk(0, "some text")], [unit_vector(4, 0)])

    assert lexical.lexical_search("", top_k=5) == []


def test_lexical_index_rebuilds_after_more_documents_are_added(isolated_retrieval):
    vector_store, _semantic, lexical, _hybrid = isolated_retrieval
    vector_store.add_documents([make_chunk(0, "alpha term")], [unit_vector(4, 0)])
    assert lexical.lexical_search("beta", top_k=5) == []

    vector_store.add_documents([make_chunk(1, "beta term")], [unit_vector(4, 1)])
    results = lexical.lexical_search("beta", top_k=5)

    assert any(r["content"] == "beta term" for r in results)


# --- hybrid fusion -----------------------------------------------------------------


def test_hybrid_search_fuses_semantic_and_lexical_candidates(isolated_retrieval, monkeypatch):
    vector_store, semantic, _lexical, hybrid = isolated_retrieval

    chunks = [
        make_chunk(0, "FastAPI dependency injection tutorial", url="https://example.com/deps/"),
        make_chunk(1, "unrelated content about gardening", url="https://example.com/garden/"),
    ]
    vector_store.add_documents(chunks, [unit_vector(4, 0), unit_vector(4, 1)])
    monkeypatch.setattr(semantic, "embed_text", lambda text: unit_vector(4, 0))

    results = hybrid.hybrid_search("dependency injection", top_k=2)

    assert results
    assert all("fusion_score" in r for r in results)
    assert results[0]["metadata"]["url"] == "https://example.com/deps/"
    # Fusion score should be normalized/bounded, not a raw distance.
    assert all(0.0 <= r["fusion_score"] <= 1.0 for r in results)


def test_hybrid_search_weights_are_configurable(isolated_retrieval, monkeypatch):
    vector_store, semantic, _lexical, hybrid = isolated_retrieval

    chunks = [
        make_chunk(0, "zzz no keyword overlap at all", url="https://example.com/a/"),
        make_chunk(1, "keyword keyword keyword match", url="https://example.com/b/"),
    ]
    vector_store.add_documents(chunks, [unit_vector(4, 0), unit_vector(4, 1)])
    # Semantic search will prefer chunk 0 (matching embedding); lexical prefers chunk 1.
    monkeypatch.setattr(semantic, "embed_text", lambda text: unit_vector(4, 0))

    lexical_heavy = hybrid.hybrid_search(
        "keyword", top_k=2, semantic_weight=0.0, lexical_weight=1.0
    )
    assert lexical_heavy[0]["metadata"]["url"] == "https://example.com/b/"

    semantic_heavy = hybrid.hybrid_search(
        "keyword", top_k=2, semantic_weight=1.0, lexical_weight=0.0
    )
    assert semantic_heavy[0]["metadata"]["url"] == "https://example.com/a/"


# --- reranking / score normalization -----------------------------------------------


def test_hybrid_reranker_scores_are_normalized_0_to_1():
    candidates = [
        {"id": "1", "content": "FastAPI OAuth2 JWT security tutorial", "fusion_score": 0.9},
        {"id": "2", "content": "unrelated gardening content", "fusion_score": 0.1},
    ]
    results = HybridReranker().rerank("OAuth2 JWT security", candidates, top_k=2)

    assert all(0.0 <= r["relevance"] <= 1.0 for r in results)


def test_hybrid_reranker_orders_higher_overlap_first():
    candidates = [
        {"id": "1", "content": "totally unrelated gardening content", "fusion_score": 0.5},
        {"id": "2", "content": "FastAPI OAuth2 JWT security authentication", "fusion_score": 0.5},
    ]
    results = HybridReranker().rerank("OAuth2 JWT security", candidates, top_k=2)

    assert results[0]["id"] == "2"
    assert results[0]["relevance"] >= results[1]["relevance"]


def test_hybrid_reranker_reorders_when_fusion_rank_disagrees_with_keywords():
    candidates = [
        {"id": "1", "content": "no relevant keywords here", "fusion_score": 0.95},
        {"id": "2", "content": "FastAPI dependency injection Depends tutorial", "fusion_score": 0.2},
    ]
    baseline_order = [c["id"] for c in candidates]
    results = HybridReranker(base_weight=0.3).rerank(
        "dependency injection Depends", candidates, top_k=2
    )

    assert [r["id"] for r in results] != baseline_order
    assert results[0]["id"] == "2"


def test_hybrid_reranker_empty_candidates_returns_empty():
    assert HybridReranker().rerank("anything", [], top_k=5) == []
