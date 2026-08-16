import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_documents
from src.config import get_settings
from src.embeddings import embed_texts
from src.manifest import content_hash, load_manifest, save_manifest
from src.scraper import scrape_site
from src.vector_store import add_documents, count

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32


def main() -> None:
    settings = get_settings()
    manifest_path = Path(settings.chroma_path).parent / "ingestion_manifest.json"
    manifest = load_manifest(manifest_path)

    logger.info("query received: ingestion run for %s", settings.sitemap_url)
    documents = scrape_site(settings.sitemap_url)
    if not documents:
        logger.warning("No documents scraped, aborting ingestion")
        return

    changed_documents = []
    for document in documents:
        current_hash = content_hash(document.content)
        if manifest.get(document.url) == current_hash:
            continue
        changed_documents.append(document)
        manifest[document.url] = current_hash

    unchanged_count = len(documents) - len(changed_documents)
    logger.info(
        "incremental ingestion: %d unchanged (skipped), %d new/changed",
        unchanged_count,
        len(changed_documents),
    )

    if not changed_documents:
        logger.info("Nothing to re-index, all pages unchanged since last run")
        save_manifest(manifest_path, manifest)
        return

    chunks = chunk_documents(changed_documents)
    logger.info("chunks created: %d total", len(chunks))
    if not chunks:
        logger.warning("No chunks produced for changed documents")
        save_manifest(manifest_path, manifest)
        return

    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        embeddings = embed_texts([chunk.content for chunk in batch])
        add_documents(batch, embeddings)
        logger.info("documents embedded: %d/%d", start + len(batch), len(chunks))

    save_manifest(manifest_path, manifest)
    logger.info("retrieval completed: collection now has %d documents", count())


if __name__ == "__main__":
    main()
