"""ARQ worker configuration reading Redis and ingestion settings from env."""

import logging
from typing import Any

from arq.connections import RedisSettings

from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, close_pool, init_pool
from rag_assistant.observability.logging import configure_logging
from rag_assistant.observability.tracing import flush_tracing
from rag_assistant.retrieval.embeddings import get_embedder
from rag_assistant.storage.object_store import S3ObjectStore
from rag_assistant.workers.ingest_worker import process_document_job

logger = logging.getLogger("rag_assistant.worker")


async def on_startup(ctx: dict[str, Any]) -> None:
    """Initialize DB pool and S3/MinIO object store once per worker process."""
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)
    apply_migrations()
    init_pool(
        database_url=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=settings.db_pool_timeout_seconds,
    )
    ctx["object_store"] = S3ObjectStore.from_settings(settings)
    ctx["embedder"] = get_embedder(
        model_name=settings.embedding_model,
        model_version=settings.embedding_version,
    )
    ctx["retry_base_seconds"] = settings.arq_retry_base_seconds
    logger.info(
        "worker_started",
        extra={
            "max_jobs": settings.arq_max_jobs,
            "job_timeout_seconds": settings.arq_job_timeout_seconds,
            "s3_bucket": settings.s3_bucket,
        },
    )


async def on_shutdown(ctx: dict[str, Any]) -> None:
    """Flush traces and close shared DB pool cleanly on worker exit."""
    flush_tracing()
    close_pool()
    logger.info("worker_stopped")


_settings = get_settings()


class WorkerSettings:
    """Entrypoint for `arq rag_assistant.workers.settings.WorkerSettings`."""

    functions = [process_document_job]
    redis_settings = RedisSettings.from_dsn(_settings.redis_url)
    max_jobs = _settings.arq_max_jobs
    job_timeout = _settings.arq_job_timeout_seconds
    max_tries = _settings.arq_max_attempts
    on_startup = on_startup
    on_shutdown = on_shutdown
