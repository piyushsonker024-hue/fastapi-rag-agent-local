from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "llama3.2"

    chroma_path: str = "./data/chroma"
    chroma_collection: str = "fastapi_docs"

    top_k: int = 5

    sitemap_url: str = "https://fastapi.tiangolo.com/sitemap.xml"

    answer_cache_max_size: int = 256
    answer_cache_ttl_seconds: float = 600

    rerank_candidate_multiplier: int = 4

    rate_limit_max_requests: int = 30
    rate_limit_window_seconds: float = 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
