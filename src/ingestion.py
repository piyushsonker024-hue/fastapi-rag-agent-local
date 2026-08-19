import logging
from dataclasses import dataclass, field

from src.chunker import chunk_document
from src.embeddings import embed_texts
from src.manifest import content_hash
from src.scraper import ScrapedDocument
from src.vector_store import add_documents, delete_by_url

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32


@dataclass
class IngestionStats:
    unchanged: int = 0
    added: int = 0
    updated: int = 0
    deleted: int = 0
    chunks_indexed: int = 0
    chunks_removed: int = 0
    urls: list[str] = field(default_factory=list)


def sync_documents(
    documents: list[ScrapedDocument],
    manifest: dict[str, str],
    embed_fn=embed_texts,
    chunk_fn=chunk_document,
) -> IngestionStats:
    """Reconcile the vector store with the current set of scraped documents.

    For every changed or new document: delete any chunks that already exist for its
    URL (so a document that now produces *fewer* chunks doesn't leave stale trailing
    chunks behind), then chunk, embed, and upsert the fresh content. For every URL
    that was previously ingested but is no longer present (removed from the sitemap),
    delete its chunks and drop it from the manifest.

    `manifest` is a plain `{url: content_hash}` mapping and is mutated in place so the
    caller can persist it with `save_manifest` afterwards. Running this twice with the
    same `documents` is idempotent: unchanged URLs are skipped entirely, and re-syncing
    a URL deletes-then-reinserts the same deterministic chunk IDs rather than
    duplicating them.
    """
    stats = IngestionStats()
    current_urls = {document.url for document in documents}

    # Pages that disappeared from the sitemap: clean up their chunks and manifest entry.
    for stale_url in list(manifest.keys() - current_urls):
        removed = delete_by_url(stale_url)
        del manifest[stale_url]
        stats.deleted += 1
        stats.chunks_removed += removed
        logger.info("document removed: %s (%d chunks)", stale_url, removed)

    for document in documents:
        current_hash = content_hash(document.content)
        previous_hash = manifest.get(document.url)

        if previous_hash == current_hash:
            stats.unchanged += 1
            continue

        is_update = previous_hash is not None
        removed = delete_by_url(document.url)
        stats.chunks_removed += removed

        chunks = chunk_fn(document)
        if chunks:
            for start in range(0, len(chunks), EMBED_BATCH_SIZE):
                batch = chunks[start : start + EMBED_BATCH_SIZE]
                embeddings = embed_fn([chunk.content for chunk in batch])
                add_documents(batch, embeddings)
            stats.chunks_indexed += len(chunks)

        manifest[document.url] = current_hash
        stats.urls.append(document.url)
        if is_update:
            stats.updated += 1
            logger.info("document updated: %s (%d -> %d chunks)", document.url, removed, len(chunks))
        else:
            stats.added += 1
            logger.info("document added: %s (%d chunks)", document.url, len(chunks))

    return stats
