"""Async ARQ ingestion task with durable Postgres job state and retry handling."""

import asyncio
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from arq import Retry
import psycopg
from psycopg_pool import PoolTimeout

from rag_assistant.config import get_settings
from rag_assistant.db import get_connection
from rag_assistant.ingestion.pipeline import IngestFileResult, ingest_file
from rag_assistant.observability.tracing import ingestion_trace, update_observation
from rag_assistant.retrieval.embeddings import Embedder
from rag_assistant.storage.object_store import ObjectStore, StorageError

logger = logging.getLogger("rag_assistant.worker")

_TRANSIENT_ERRORS = (
    StorageError,
    psycopg.OperationalError,
    psycopg.InterfaceError,
    psycopg.errors.DeadlockDetected,
    psycopg.errors.SerializationFailure,
    PoolTimeout,
    OSError,
    TimeoutError,
)


@dataclass(frozen=True)
class _JobClaim:
    job_id: str
    tenant_id: str
    document_id: int
    source_uri: str
    filename: str
    object_key: str
    classification: str
    allowed_roles: list[str]
    attempts: int
    max_attempts: int


def _claim_job(job_id: str) -> tuple[str, _JobClaim | None]:
    """Atomically claim a queued/retrying job for processing.

    Locks documents before ingestion_jobs to match API route lock ordering and avoid deadlocks.
    Returns ("missing" | "done" | "failed" | "missing_object" | "claimed", claim).
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT j.tenant_id, j.document_id
                FROM ingestion_jobs j
                WHERE j.id = %s
                """,
                (job_id,),
            )
            lookup = cur.fetchone()
            if lookup is None:
                return "missing", None
            tenant_id, document_id = lookup

            cur.execute(
                """
                SELECT source_uri, filename, object_key, classification, allowed_roles
                FROM documents
                WHERE id = %s AND tenant_id = %s
                FOR UPDATE
                """,
                (document_id, tenant_id),
            )
            doc_row = cur.fetchone()
            if doc_row is None:
                return "missing", None
            source_uri, filename, object_key, classification, allowed_roles = doc_row

            cur.execute(
                """
                SELECT status, attempts, max_attempts
                FROM ingestion_jobs
                WHERE id = %s AND tenant_id = %s
                FOR UPDATE
                """,
                (job_id, tenant_id),
            )
            job_row = cur.fetchone()
            if job_row is None:
                return "missing", None
            status, attempts, max_attempts = job_row

            if status in {"done", "failed"}:
                return str(status), None

            if not object_key:
                cur.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed',
                        attempts = attempts + 1,
                        error_message = 'Document has no object_key in storage.',
                        finished_at = now()
                    WHERE id = %s
                    """,
                    (job_id,),
                )
                conn.commit()
                return "missing_object", None

            next_attempts = int(attempts) + 1
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'processing',
                    attempts = %s,
                    started_at = COALESCE(started_at, now()),
                    error_message = NULL
                WHERE id = %s
                """,
                (next_attempts, job_id),
            )
            cur.execute(
                """
                UPDATE documents
                SET status = 'processing',
                    error_message = NULL,
                    updated_at = now()
                WHERE id = %s AND tenant_id = %s
                """,
                (document_id, tenant_id),
            )
        conn.commit()

    return (
        "claimed",
        _JobClaim(
            job_id=job_id,
            tenant_id=str(tenant_id),
            document_id=int(document_id),
            source_uri=str(source_uri),
            filename=str(filename),
            object_key=str(object_key),
            classification=str(classification),
            allowed_roles=list(allowed_roles or ["employee"]),
            attempts=next_attempts,
            max_attempts=int(max_attempts),
        ),
    )


def _mark_job_done(job_id: str, chunk_count: int) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'done',
                    chunk_count = %s,
                    error_message = NULL,
                    finished_at = now()
                WHERE id = %s
                """,
                (chunk_count, job_id),
            )
        conn.commit()


def _mark_job_failed(job_id: str, tenant_id: str, document_id: int, error_message: str) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'failed',
                    error_message = %s,
                    finished_at = now()
                WHERE id = %s
                """,
                (error_message, job_id),
            )
            cur.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error_message = %s,
                    updated_at = now()
                WHERE id = %s AND tenant_id = %s
                """,
                (error_message, document_id, tenant_id),
            )
        conn.commit()


def _mark_job_retrying(job_id: str, error_message: str) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'retrying',
                    error_message = %s
                WHERE id = %s
                """,
                (error_message, job_id),
            )
        conn.commit()


def _run_ingestion_sync(
    claim: _JobClaim,
    object_store: ObjectStore,
    *,
    force: bool,
    embedder: Embedder | None,
) -> tuple[IngestFileResult, int]:
    tmp_path: Path | None = None
    try:
        suffix = Path(claim.filename).suffix.lower()
        tmp_path = object_store.download_to_temp(claim.object_key, suffix=suffix)
        with get_connection() as conn:
            result = ingest_file(
                conn=conn,
                tenant_id=claim.tenant_id,
                file_path=tmp_path,
                embedder=embedder,
                force=force,
                classification=claim.classification,
                allowed_roles=claim.allowed_roles,
                source_uri_override=claim.source_uri,
                filename_override=claim.filename,
                reraise_transient=True,
            )
            chunk_count = result.chunk_count
            if result.status == "skipped":
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT COUNT(*) FROM chunks WHERE document_id = %s AND tenant_id = %s",
                        (claim.document_id, claim.tenant_id),
                    )
                    chunk_count = int(cur.fetchone()[0])
            return result, chunk_count
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


async def process_document_job(
    ctx: dict[str, Any],
    job_id: str,
    force: bool = False,
) -> dict[str, Any]:
    """ARQ task that downloads an S3/MinIO object, ingests it, and syncs job state."""
    with ingestion_trace(job_id=job_id, force=force) as obs:
        state, claim = await asyncio.to_thread(_claim_job, job_id)
        if state in {"missing", "done", "failed", "missing_object"} or claim is None:
            logger.info("worker_job_skipped", extra={"job_id": job_id, "reason": state})
            update_observation(obs, metadata={"job_id": job_id, "force": force, "status": state})
            return {"job_id": job_id, "status": state}

        object_store: ObjectStore = ctx["object_store"]
        embedder: Embedder | None = ctx.get("embedder")
        retry_base = int(ctx.get("retry_base_seconds", get_settings().arq_retry_base_seconds))
        base_meta: dict[str, Any] = {
            "job_id": job_id,
            "force": force,
            "tenant_id": claim.tenant_id,
            "document_id": claim.document_id,
            "attempt": claim.attempts,
            "max_attempts": claim.max_attempts,
        }

        try:
            result, chunk_count = await asyncio.to_thread(
                _run_ingestion_sync,
                claim,
                object_store,
                force=force,
                embedder=embedder,
            )
        except _TRANSIENT_ERRORS as exc:
            err_msg = str(exc)
            effective_attempt = max(claim.attempts, int(ctx.get("job_try", claim.attempts)))
            if effective_attempt < claim.max_attempts:
                defer_seconds = retry_base * (2 ** (effective_attempt - 1))
                logger.warning(
                    "worker_job_retrying",
                    extra={
                        "job_id": job_id,
                        "document_id": claim.document_id,
                        "attempt": effective_attempt,
                        "max_attempts": claim.max_attempts,
                        "defer_seconds": defer_seconds,
                        "error": err_msg,
                    },
                )
                await asyncio.to_thread(_mark_job_retrying, job_id, err_msg)
                update_observation(
                    obs,
                    metadata={
                        **base_meta,
                        "attempt": effective_attempt,
                        "status": "retrying",
                        "defer_seconds": defer_seconds,
                        "error_message": err_msg,
                    },
                )
                raise Retry(defer=defer_seconds) from exc

            logger.error(
                "worker_job_retries_exhausted",
                extra={
                    "job_id": job_id,
                    "document_id": claim.document_id,
                    "attempts": effective_attempt,
                    "error": err_msg,
                },
            )
            await asyncio.to_thread(
                _mark_job_failed,
                job_id,
                claim.tenant_id,
                claim.document_id,
                err_msg,
            )
            update_observation(
                obs,
                metadata={
                    **base_meta,
                    "attempt": effective_attempt,
                    "status": "failed",
                    "error_message": err_msg,
                },
            )
            return {"job_id": job_id, "status": "failed", "error": err_msg}
        except Exception as exc:
            err_msg = str(exc)
            logger.exception(
                "worker_job_unexpected_failure",
                extra={"job_id": job_id, "document_id": claim.document_id},
            )
            await asyncio.to_thread(
                _mark_job_failed,
                job_id,
                claim.tenant_id,
                claim.document_id,
                err_msg,
            )
            update_observation(
                obs,
                metadata={**base_meta, "status": "failed", "error_message": err_msg},
            )
            return {"job_id": job_id, "status": "failed", "error": err_msg}

        if result.status == "failed":
            err_msg = result.error or "Ingestion failed."
            logger.warning(
                "worker_job_permanent_failure",
                extra={
                    "job_id": job_id,
                    "document_id": claim.document_id,
                    "error": err_msg,
                },
            )
            await asyncio.to_thread(
                _mark_job_failed,
                job_id,
                claim.tenant_id,
                claim.document_id,
                err_msg,
            )
            update_observation(
                obs,
                metadata={**base_meta, "status": "failed", "error_message": err_msg},
            )
            return {"job_id": job_id, "status": "failed", "error": err_msg}

        await asyncio.to_thread(_mark_job_done, job_id, chunk_count)
        update_observation(
            obs,
            metadata={
                **base_meta,
                "status": "done",
                "ingest_status": result.status,
                "chunk_count": chunk_count,
            },
        )
        logger.info(
            "worker_job_done",
            extra={
                "job_id": job_id,
                "document_id": claim.document_id,
                "chunk_count": chunk_count,
                "ingest_status": result.status,
            },
        )
        return {
            "job_id": job_id,
            "status": "done",
            "chunk_count": chunk_count,
        }
