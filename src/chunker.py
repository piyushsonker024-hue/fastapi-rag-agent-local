import logging
import re
from dataclasses import dataclass
from urllib.parse import urlparse

from src.scraper import ScrapedDocument

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_OVERLAP = 150
MIN_CHUNK_SIZE = 200

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6} ")


@dataclass
class Chunk:
    content: str
    url: str
    title: str
    source: str
    chunk_index: int

    def metadata(self) -> dict:
        return {
            "url": self.url,
            "title": self.title,
            "source": self.source,
            "chunk_index": self.chunk_index,
        }


def _split_into_units(content: str) -> list[str]:
    units: list[str] = []
    pos = 0
    for match in _CODE_FENCE_RE.finditer(content):
        before = content[pos : match.start()].strip()
        if before:
            units.extend(p.strip() for p in before.split("\n\n") if p.strip())
        units.append(match.group().strip())
        pos = match.end()

    tail = content[pos:].strip()
    if tail:
        units.extend(p.strip() for p in tail.split("\n\n") if p.strip())

    return units


def _headings_for_units(units: list[str]) -> list[str | None]:
    """The nearest preceding heading for each unit, so mid-section chunks can carry context."""
    headings: list[str | None] = []
    current_heading: str | None = None
    for unit in units:
        if _HEADING_RE.match(unit):
            headings.append(None)
            current_heading = unit
        else:
            headings.append(current_heading)
    return headings


def _start_chunk(prefix: str, unit: str, heading: str | None) -> str:
    """Open a new chunk with `unit`, prefixed by `prefix` (an overlap tail, if any)
    and by the section heading, unless the heading is already present or redundant.
    """
    if heading and not unit.startswith(heading) and heading not in prefix.splitlines():
        prefix = f"{prefix}\n\n{heading}" if prefix else heading
    return f"{prefix}\n\n{unit}" if prefix else unit


def _pack_units(
    units: list[str], chunk_size: int, overlap: int
) -> list[str]:
    headings = _headings_for_units(units)
    chunks: list[str] = []
    current = ""

    for unit, heading in zip(units, headings):
        if not current:
            current = _start_chunk("", unit, heading)
        elif len(current) < MIN_CHUNK_SIZE or len(current) + 2 + len(unit) <= chunk_size:
            current += "\n\n" + unit
        else:
            chunks.append(current)
            tail = current[-overlap:] if len(current) > overlap else current
            current = _start_chunk(tail, unit, heading)

    if current:
        chunks.append(current)

    # Merge a too-small trailing chunk into the previous one to avoid slivers.
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK_SIZE:
        chunks[-2] = chunks[-2] + "\n\n" + chunks[-1]
        chunks.pop()

    return chunks


def chunk_document(
    document: ScrapedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    units = _split_into_units(document.content)
    if not units:
        return []

    texts = _pack_units(units, chunk_size, overlap)
    source = urlparse(document.url).netloc

    chunks = [
        Chunk(
            content=text,
            url=document.url,
            title=document.title,
            source=source,
            chunk_index=index,
        )
        for index, text in enumerate(texts)
    ]

    logger.info("chunks created: %d for %s", len(chunks), document.url)
    return chunks


def chunk_documents(
    documents: list[ScrapedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for document in documents:
        all_chunks.extend(chunk_document(document, chunk_size, overlap))
    return all_chunks
