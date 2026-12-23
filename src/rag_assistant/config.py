"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the RAG assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://rag:rag_password@localhost:5432/rag_assistant"
    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)
    db_pool_timeout_seconds: float = Field(default=10.0, gt=0)
    db_connect_timeout_seconds: int = Field(default=5, ge=2)
    redis_url: str = "redis://localhost:6379/0"
    redis_health_timeout_seconds: float = Field(default=2.0, gt=0)
    log_level: str = "INFO"
    log_json: bool = True
    jwt_secret_key: str | None = None
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=1, le=1440)
    storage_backend: Literal["local", "s3"] = "s3"
    s3_bucket: str = "rag-assistant-documents"
    s3_region: str = "us-east-1"
    s3_endpoint_url: str | None = None
    s3_public_endpoint_url: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_addressing_style: Literal["auto", "path", "virtual"] = "auto"
    s3_presign_expires_seconds: int = Field(default=300, ge=60, le=3600)
    max_upload_mb: int = Field(default=25, ge=1, le=200)
    arq_max_jobs: int = Field(default=4, ge=1)
    arq_job_timeout_seconds: int = Field(default=300, ge=30)
    arq_retry_base_seconds: int = Field(default=5, ge=1)
    arq_max_attempts: int = Field(default=3, ge=1, le=10)
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    observability_capture_content: bool = False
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

    @model_validator(mode="after")
    def _validate_pool_sizes(self) -> "Settings":
        if self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError("db_pool_max_size must be >= db_pool_min_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
