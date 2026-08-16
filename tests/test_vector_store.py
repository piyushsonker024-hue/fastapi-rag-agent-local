import importlib

import pytest

from src.chunker import Chunk
from src.config import get_settings


@pytest.fixture
def isolated_vector_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    monkeypatch.setenv("CHROMA_COLLECTION", "test_collection")
    get_settings.cache_clear()

    import src.vector_store as vector_store

    importlib.reload(vector_store)
    yield vector_store

    get_settings.cache_clear()


def make_chunk(index: int, url: str = "https://example.com/doc/") -> Chunk:
    return Chunk(content=f"content {index}", url=url, title="Doc", source="example.com", chunk_index=index)


def make_embedding(seed: float) -> list[float]:
    return [seed] * 8


def test_add_documents_and_count(isolated_vector_store):
    chunks = [make_chunk(0), make_chunk(1)]
    embeddings = [make_embedding(0.1), make_embedding(0.2)]

    isolated_vector_store.add_documents(chunks, embeddings)

    assert isolated_vector_store.count() == 2


def test_add_documents_is_idempotent(isolated_vector_store):
    chunks = [make_chunk(0), make_chunk(1)]
    embeddings = [make_embedding(0.1), make_embedding(0.2)]

    isolated_vector_store.add_documents(chunks, embeddings)
    isolated_vector_store.add_documents(chunks, embeddings)

    assert isolated_vector_store.count() == 2


def test_search_returns_content_and_metadata(isolated_vector_store):
    chunks = [make_chunk(0), make_chunk(1)]
    embeddings = [make_embedding(0.1), make_embedding(0.9)]
    isolated_vector_store.add_documents(chunks, embeddings)

    results = isolated_vector_store.search(make_embedding(0.1), top_k=1)

    assert len(results) == 1
    assert results[0]["content"] == "content 0"
    assert results[0]["metadata"]["url"] == "https://example.com/doc/"
    assert "distance" in results[0]


def test_add_documents_mismatched_lengths_raises(isolated_vector_store):
    with pytest.raises(ValueError):
        isolated_vector_store.add_documents([make_chunk(0)], [])


def test_clear_removes_collection(isolated_vector_store):
    isolated_vector_store.add_documents([make_chunk(0)], [make_embedding(0.1)])
    assert isolated_vector_store.count() == 1

    isolated_vector_store.clear()

    assert isolated_vector_store.count() == 0
