import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.ingestion import sync_documents
from src.manifest import load_manifest, save_manifest
from src.scraper import scrape_site
from src.vector_store import count

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    manifest_path = Path(settings.chroma_path).parent / "ingestion_manifest.json"
    manifest = load_manifest(manifest_path)

    logger.info("query received: ingestion run for %s", settings.sitemap_url)
    documents = scrape_site(settings.sitemap_url)
    if not documents:
        logger.warning("No documents scraped, aborting ingestion")
        return

    stats = sync_documents(documents, manifest)
    save_manifest(manifest_path, manifest)

    logger.info(
        "incremental ingestion: %d unchanged, %d added, %d updated, %d deleted "
        "(%d chunks indexed, %d chunks removed)",
        stats.unchanged,
        stats.added,
        stats.updated,
        stats.deleted,
        stats.chunks_indexed,
        stats.chunks_removed,
    )
    logger.info("retrieval completed: collection now has %d documents", count())


if __name__ == "__main__":
    main()
