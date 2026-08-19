import hashlib
import logging

import chromadb

from src.chunker import Chunk
from src.config import get_settings

logger = logging.getLogger(__name__)

_settings = get_settings()
_client = chromadb.PersistentClient(path=_settings.chroma_path)


def _chunk_id(chunk: Chunk) -> str:
    digest = hashlib.sha256(f"{chunk.url}::{chunk.chunk_index}".encode()).hexdigest()
    return digest[:32]


def _get_collection():
    return _client.get_or_create_collection(name=_settings.chroma_collection)


def add_documents(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    if not chunks:
        return
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must be the same length")

    collection = _get_collection()
    collection.upsert(
        ids=[_chunk_id(chunk) for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk.content for chunk in chunks],
        metadatas=[chunk.metadata() for chunk in chunks],
    )
    logger.info("documents inserted: %d", len(chunks))


def search(query_embedding: list[float], top_k: int) -> list[dict]:
    collection = _get_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {"id": doc_id, "content": doc, "metadata": meta, "distance": dist}
        for doc_id, doc, meta, dist in zip(ids, documents, metadatas, distances)
    ]


def get_all() -> list[dict]:
    """Return every chunk currently stored, for building in-memory indexes (e.g. BM25)."""
    collection = _get_collection()
    results = collection.get(include=["documents", "metadatas"])

    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])

    return [
        {"id": doc_id, "content": doc, "metadata": meta}
        for doc_id, doc, meta in zip(ids, documents, metadatas)
    ]


def get_ids_by_url(url: str) -> list[str]:
    collection = _get_collection()
    results = collection.get(where={"url": url}, include=[])
    return results.get("ids", [])


def delete_by_url(url: str) -> int:
    """Delete every chunk belonging to `url`. Returns the number of chunks removed.

    This is the correctness fix for incremental ingestion: it removes *all* previously
    indexed chunks for a page before its (possibly differently-chunked) replacement is
    inserted, so a document that shrinks doesn't leave orphaned trailing chunks behind.
    """
    ids = get_ids_by_url(url)
    if not ids:
        return 0
    collection = _get_collection()
    collection.delete(ids=ids)
    logger.info("chunks deleted: %d for %s", len(ids), url)
    return len(ids)


def delete_by_ids(ids: list[str]) -> None:
    if not ids:
        return
    collection = _get_collection()
    collection.delete(ids=ids)


def count() -> int:
    return _get_collection().count()


def clear() -> None:
    _client.delete_collection(name=_settings.chroma_collection)
    logger.info("collection cleared: %s", _settings.chroma_collection)
