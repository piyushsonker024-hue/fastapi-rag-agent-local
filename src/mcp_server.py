from mcp.server.mcpserver import MCPServer

from src.config import get_settings
from src.embeddings import embed_text
from src.rag import ask as rag_ask
from src.rag import dedupe_sources
from src.vector_store import count, search

_settings = get_settings()

mcp = MCPServer(name="fastapi-rag-agent")


@mcp.tool()
def search_docs(query: str, top_k: int = 5) -> list[dict]:
    """Search the indexed FastAPI documentation and return the most relevant chunks."""
    query_embedding = embed_text(query)
    return search(query_embedding, top_k=top_k)


@mcp.tool()
def ask_docs(question: str) -> dict:
    """Run the full RAG pipeline: retrieve relevant docs and generate a grounded answer with citations."""
    result = rag_ask(question)
    return {
        "answer": result.answer,
        "sources": [
            {"title": source.title, "url": source.url, "relevance": source.relevance}
            for source in result.sources
        ],
    }


@mcp.tool()
def format_citations(documents: list[dict]) -> list[dict]:
    """Normalize a list of retrieved documents (as returned by search_docs) into deduplicated citations."""
    sources = dedupe_sources(documents)
    return [
        {"title": source.title, "url": source.url, "relevance": source.relevance}
        for source in sources
    ]


@mcp.tool()
def kb_status() -> dict:
    """Return knowledge-base status: document count, collection name, and embedding model."""
    return {
        "document_count": count(),
        "collection": _settings.chroma_collection,
        "embedding_model": _settings.embedding_model,
        "llm_model": _settings.llm_model,
    }


if __name__ == "__main__":
    mcp.run()
