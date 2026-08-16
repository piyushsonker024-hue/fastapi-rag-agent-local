import logging

from ollama import Client

from src.config import get_settings

logger = logging.getLogger(__name__)

_settings = get_settings()
_client = Client(host=_settings.ollama_host)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    try:
        response = _client.embed(model=_settings.embedding_model, input=texts)
    except Exception:
        logger.exception("Embedding generation failed")
        raise
    return response["embeddings"]


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
