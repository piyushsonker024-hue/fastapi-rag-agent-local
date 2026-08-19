from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # --- Ollama / models -------------------------------------------------
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "llama3.2"

    # --- Vector store ------------------------------------------------------
    chroma_path: str = "./data/chroma"
    chroma_collection: str = "fastapi_docs"

    # --- Retrieval ---------------------------------------------------------
    top_k: int = 5
    rerank_candidate_multiplier: int = 4

    # Hybrid fusion weights (semantic vs. lexical/BM25). Not required to sum to 1;
    # they are normalized at fusion time.
    semantic_weight: float = 0.7
    lexical_weight: float = 0.3

    # "hybrid" (default, lightweight, no extra model) or "llm" (uses llm_model to
    # score candidates via a prompt - slower, optional, falls back to hybrid on failure).
    reranker_backend: str = "hybrid"

    sitemap_url: str = "https://fastapi.tiangolo.com/sitemap.xml"

    # --- Answer cache --------------------------------------------------------
    answer_cache_max_size: int = 256
    answer_cache_ttl_seconds: float = 600

    # --- Rate limiting -------------------------------------------------------
    rate_limit_max_requests: int = 30
    rate_limit_window_seconds: float = 60

    # --- Agent ---------------------------------------------------------------
    max_agent_iterations: int = 3
    min_relevance_score: float = 0.3
    min_evidence_chunks: int = 2
    # If True, an additional (slower) LLM-based evidence sufficiency check backs up
    # the deterministic signals. Off by default to keep the agent loop fast/local.
    evidence_llm_judge: bool = False
    max_citation_regeneration_attempts: int = 1

    # --- Conversation ----------------------------------------------------------
    max_conversation_messages: int = 10

    # --- Logging ---------------------------------------------------------------
    debug_logging: bool = False

    @property
    def semantic_weight_normalized(self) -> float:
        total = self.semantic_weight + self.lexical_weight
        return self.semantic_weight / total if total else 0.5

    @property
    def lexical_weight_normalized(self) -> float:
        total = self.semantic_weight + self.lexical_weight
        return self.lexical_weight / total if total else 0.5


@lru_cache
def get_settings() -> Settings:
    return Settings()
