"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the RAG assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://rag:rag_password@localhost:5432/rag_assistant"
    llm_provider: str = "ollama"
    llm_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 60.0
    abstention_threshold: float = 0.55
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_version: str = "1.0"
    embedding_dimensions: int = 384
    embedding_query_prefix: str | None = None
    reranker_model: str = "BAAI/bge-reranker-base"
    use_reranker: bool = False
    use_query_rewriter: bool = False
    rerank_candidate_k: int = 20
    reranker_abstention_threshold: float | None = None
    chunk_strategy: str = "structure"
    chunk_size: int = 400
    chunk_overlap: int = 60
    chunking_version: str = "1.0"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
