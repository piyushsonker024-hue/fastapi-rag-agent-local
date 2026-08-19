from src.embeddings import embed_text
from src.vector_store import search as vector_search


def semantic_search(query: str, top_k: int) -> list[dict]:
    """Vector similarity search over the local Ollama embedding index (ChromaDB)."""
    query_embedding = embed_text(query)
    return vector_search(query_embedding, top_k=top_k)
