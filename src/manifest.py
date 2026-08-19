import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def load_manifest(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        logger.warning("Ingestion manifest at %s is unreadable, starting fresh", path)
        return {}


def save_manifest(path: Path, manifest: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def manifest_version(path: Path) -> str:
    """A cheap fingerprint of the knowledge base's ingestion state.

    Changes whenever `save_manifest` writes a new manifest (i.e. whenever ingestion
    adds, changes, or removes a document), so callers can use it as part of a cache
    key to avoid serving stale answers after a knowledge-base update, without needing
    an explicit cache-invalidation call between the ingestion process and the API
    process.
    """
    try:
        stat = path.stat()
    except OSError:
        return "no-manifest"
    return f"{stat.st_mtime_ns}:{stat.st_size}"
