import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer

from src.agent import get_agent
from src.config import get_settings
from src.rag import dedupe_sources, retrieve
from src.vector_store import count

_settings = get_settings()

mcp = MCPServer(name="fastapi-rag-agent")


@mcp.tool()
def search_docs(query: str, top_k: int = 5) -> list[dict]:
    """Search the indexed FastAPI documentation (hybrid semantic + lexical retrieval,
    reranked) and return the most relevant chunks. Uses the same retrieval pipeline
    as the HTTP API and the agent, so results are consistent across all three."""
    results = retrieve(query, top_k=top_k)
    return [
        {
            "content": result["content"],
            "url": result["metadata"]["url"],
            "title": result["metadata"].get("title", ""),
            "relevance": result.get("relevance", 0.0),
        }
        for result in results
    ]


@mcp.tool()
def ask_docs(question: str, session_id: str | None = None) -> dict:
    """Run the full agentic RAG pipeline: iterative search/evidence-check/query
    rewriting, grounded answer generation, and citation validation. Returns the
    answer with verified citations."""
    result = get_agent().run(question, session_id=session_id)
    return {
        "answer": result.answer,
        "sources": [
            {"title": source.title, "url": source.url, "relevance": source.relevance}
            for source in result.sources
        ],
        "metadata": result.metadata,
    }


@mcp.tool()
def format_citations(documents: list[dict]) -> list[dict]:
    """Normalize a list of retrieved documents (as returned by search_docs, or raw
    vector-store results) into deduplicated citations."""
    normalized = [
        {
            "content": doc.get("content", ""),
            "metadata": {"url": doc.get("url") or doc.get("metadata", {}).get("url"), "title": doc.get("title", "")},
            "relevance": doc.get("relevance", 0.0),
        }
        for doc in documents
    ]
    sources = dedupe_sources(normalized)
    return [
        {"title": source.title, "url": source.url, "relevance": source.relevance}
        for source in sources
    ]


@mcp.tool()
def kb_status() -> dict:
    """Return knowledge-base status: document count, collection name, and active models."""
    return {
        "document_count": count(),
        "collection": _settings.chroma_collection,
        "embedding_model": _settings.embedding_model,
        "llm_model": _settings.llm_model,
        "max_agent_iterations": _settings.max_agent_iterations,
    }


if __name__ == "__main__":
    mcp.run()
