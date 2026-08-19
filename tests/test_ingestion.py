import importlib

import pytest

from src.chunker import Chunk
from src.config import get_settings
from src.scraper import ScrapedDocument


@pytest.fixture
def isolated_ingestion(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    monkeypatch.setenv("CHROMA_COLLECTION", "test_ingestion")
    get_settings.cache_clear()

    import src.vector_store as vector_store

    importlib.reload(vector_store)
    import src.ingestion as ingestion

    importlib.reload(ingestion)

    yield ingestion, vector_store

    get_settings.cache_clear()


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [[0.1] * 8 for _ in texts]


def make_chunks(url: str, count: int) -> list[Chunk]:
    return [
        Chunk(content=f"chunk {i} of {url}", url=url, title="Doc", source="example.com", chunk_index=i)
        for i in range(count)
    ]


def doc(url: str, content: str) -> ScrapedDocument:
    return ScrapedDocument(url=url, title="Doc", content=content)


URL = "https://example.com/page/"


def test_unchanged_document_is_skipped(isolated_ingestion):
    ingestion, vector_store = isolated_ingestion
    manifest: dict[str, str] = {}

    chunker = lambda document: make_chunks(document.url, 5)  # noqa: E731
    ingestion.sync_documents([doc(URL, "content v1")], manifest, embed_fn=fake_embed, chunk_fn=chunker)
    assert vector_store.count() == 5

    stats = ingestion.sync_documents(
        [doc(URL, "content v1")], manifest, embed_fn=fake_embed, chunk_fn=chunker
    )

    assert stats.unchanged == 1
    assert stats.updated == 0
    assert vector_store.count() == 5


def test_changed_document_with_more_chunks(isolated_ingestion):
    ingestion, vector_store = isolated_ingestion
    manifest: dict[str, str] = {}

    ingestion.sync_documents(
        [doc(URL, "v1")], manifest, embed_fn=fake_embed, chunk_fn=lambda d: make_chunks(d.url, 3)
    )
    assert vector_store.count() == 3

    stats = ingestion.sync_documents(
        [doc(URL, "v2")], manifest, embed_fn=fake_embed, chunk_fn=lambda d: make_chunks(d.url, 5)
    )

    assert stats.updated == 1
    assert vector_store.count() == 5


def test_changed_document_with_fewer_chunks_removes_orphans(isolated_ingestion):
    ingestion, vector_store = isolated_ingestion
    manifest: dict[str, str] = {}

    ingestion.sync_documents(
        [doc(URL, "v1")], manifest, embed_fn=fake_embed, chunk_fn=lambda d: make_chunks(d.url, 5)
    )
    assert vector_store.count() == 5

    stats = ingestion.sync_documents(
        [doc(URL, "v2")], manifest, embed_fn=fake_embed, chunk_fn=lambda d: make_chunks(d.url, 2)
    )

    # The old chunk 3 and chunk 4 must not remain in the vector store.
    assert stats.updated == 1
    assert vector_store.count() == 2
    remaining_ids = set(vector_store.get_ids_by_url(URL))
    old_chunk_3_id = vector_store._chunk_id(Chunk("x", URL, "Doc", "example.com", 3))
    old_chunk_4_id = vector_store._chunk_id(Chunk("x", URL, "Doc", "example.com", 4))
    assert old_chunk_3_id not in remaining_ids
    assert old_chunk_4_id not in remaining_ids


def test_completely_removed_document_is_deleted(isolated_ingestion):
    ingestion, vector_store = isolated_ingestion
    manifest: dict[str, str] = {}

    other_url = "https://example.com/other/"
    ingestion.sync_documents(
        [doc(URL, "v1"), doc(other_url, "v1")],
        manifest,
        embed_fn=fake_embed,
        chunk_fn=lambda d: make_chunks(d.url, 3),
    )
    assert vector_store.count() == 6

    stats = ingestion.sync_documents(
        [doc(other_url, "v1")], manifest, embed_fn=fake_embed, chunk_fn=lambda d: make_chunks(d.url, 3)
    )

    assert stats.deleted == 1
    assert URL not in manifest
    assert vector_store.count() == 3
    assert vector_store.get_ids_by_url(URL) == []


def test_repeated_ingestion_is_idempotent(isolated_ingestion):
    ingestion, vector_store = isolated_ingestion
    manifest: dict[str, str] = {}
    chunker = lambda document: make_chunks(document.url, 4)  # noqa: E731

    for _ in range(3):
        ingestion.sync_documents([doc(URL, "same content")], manifest, embed_fn=fake_embed, chunk_fn=chunker)

    assert vector_store.count() == 4


def test_deterministic_chunk_ids(isolated_ingestion):
    _, vector_store = isolated_ingestion
    chunk_a = Chunk(content="hello", url=URL, title="Doc", source="example.com", chunk_index=2)
    chunk_b = Chunk(content="different content", url=URL, title="Doc", source="example.com", chunk_index=2)

    # Chunk ID depends only on (url, chunk_index), not on content, so re-embedding the
    # same position always upserts rather than duplicating.
    assert vector_store._chunk_id(chunk_a) == vector_store._chunk_id(chunk_b)

    other_index = Chunk(content="hello", url=URL, title="Doc", source="example.com", chunk_index=3)
    assert vector_store._chunk_id(chunk_a) != vector_store._chunk_id(other_index)
