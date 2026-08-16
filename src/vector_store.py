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

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {"content": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]


def count() -> int:
    return _get_collection().count()


def clear() -> None:
    _client.delete_collection(name=_settings.chroma_collection)
    logger.info("collection cleared: %s", _settings.chroma_collection)
