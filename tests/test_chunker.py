from src.chunker import chunk_document
from src.scraper import ScrapedDocument


def make_doc(content: str, url: str = "https://fastapi.tiangolo.com/tutorial/") -> ScrapedDocument:
    return ScrapedDocument(url=url, title="Tutorial", content=content)


def test_chunk_document_retains_source_url_and_index():
    doc = make_doc("# Heading\n\n" + ("word " * 400))
    chunks = chunk_document(doc)

    assert len(chunks) > 0
    for index, chunk in enumerate(chunks):
        assert chunk.url == doc.url
        assert chunk.title == doc.title
        assert chunk.chunk_index == index
        assert chunk.source == "fastapi.tiangolo.com"


def test_chunk_document_keeps_code_blocks_atomic():
    code = "```\ndef f():\n    return 1\n```"
    doc = make_doc(f"# Intro\n\nSome text before.\n\n{code}\n\nSome text after.")
    chunks = chunk_document(doc)

    joined = "\n\n".join(chunk.content for chunk in chunks)
    assert code in joined


def test_chunk_document_respects_target_size():
    doc = make_doc("# Heading\n\n" + ("word " * 2000))
    chunks = chunk_document(doc)

    # allow slack for overlap + a single oversized unit, but chunks shouldn't be wildly larger
    for chunk in chunks[:-1]:
        assert len(chunk.content) <= 1200 + 300


def test_chunk_document_avoids_tiny_trailing_chunks():
    doc = make_doc("# Heading\n\n" + ("word " * 400) + "\n\nshort tail")
    chunks = chunk_document(doc)

    if len(chunks) > 1:
        assert len(chunks[-1].content) >= 200


def test_chunk_document_empty_content_returns_no_chunks():
    doc = make_doc("")
    assert chunk_document(doc) == []


def test_chunk_document_carries_heading_context_without_duplication():
    content = "# Query Parameters\n\n" + ("para " * 300) + "\n\n" + ("more text " * 300)
    doc = make_doc(content)
    chunks = chunk_document(doc)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) >= 200
        assert chunk.content.count("# Query Parameters") <= 1
    # A later chunk that isn't itself the heading should still carry the section context.
    assert any("# Query Parameters" in chunk.content for chunk in chunks[1:])
