"""Idempotent document ingestion pipeline with SHA-256 change detection."""

from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path

from pgvector import Vector
import psycopg
from psycopg_pool import PoolTimeout

from rag_assistant.config import get_settings
from rag_assistant.db import get_connection
from rag_assistant.ingestion.chunking import (
    ChunkingConfig,
    TokenEncoder,
    chunk_document,
)
from rag_assistant.ingestion.extractors import extract_document
from rag_assistant.retrieval.embeddings import Embedder, get_embedder
from rag_assistant.retrieval.permissions import (
    DEFAULT_ALLOWED_ROLES,
    normalize_classification,
    normalize_roles,
)

logger = logging.getLogger(__name__)


def _normalize_permissions(
    classification: str,
    allowed_roles: list[str] | None,
) -> tuple[str, list[str]]:
    """Validate document classification and normalize allowed role names."""
    normalized_class = normalize_classification(classification)
    if allowed_roles is None:
        roles = list(DEFAULT_ALLOWED_ROLES)
    else:
        roles = normalize_roles(allowed_roles)
        if not roles:
            raise ValueError("allowed_roles must contain at least one non-empty role.")
    return normalized_class, roles


@dataclass(frozen=True)
class IngestFileResult:
    """Outcome of ingesting a single file."""

    path: str
    status: str  # 'done' | 'skipped' | 'failed'
    document_id: int | None
    chunk_count: int = 0
    error: str | None = None


@dataclass
class IngestSummary:
    """Aggregated outcome for an ingestion run."""

    tenant_id: str
    total: int = 0
    done: int = 0
    skipped: int = 0
    failed: int = 0
    pruned: int = 0
    results: list[IngestFileResult] = field(default_factory=list)


def bump_corpus_version(cur: psycopg.Cursor, tenant_id: str) -> int:
    """Increment a tenant's corpus_version (creating the row if absent)."""
    cur.execute(
        """
        INSERT INTO tenant_state (tenant_id, corpus_version, updated_at)
        VALUES (%s, 1, now())
        ON CONFLICT (tenant_id) DO UPDATE
        SET corpus_version = tenant_state.corpus_version + 1,
            updated_at = now()
        RETURNING corpus_version
        """,
        (tenant_id,),
    )
    return int(cur.fetchone()[0])


def prune_missing_local_documents(
    conn: psycopg.Connection,
    tenant_id: str,
    root_path: Path,
    active_source_uris: set[str],
) -> int:
    """Delete local-storage documents under root_path that no longer exist on disk."""
    if not root_path.is_dir():
        return 0
    prefix = f"{root_path.resolve()}{os.sep}"
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source_uri
            FROM documents
            WHERE tenant_id = %s
              AND storage_backend = 'local'
            """,
            (tenant_id,),
        )
        stale_ids = [
            int(doc_id)
            for doc_id, source_uri in cur.fetchall()
            if str(source_uri).startswith(prefix) and str(source_uri) not in active_source_uris
        ]
        if not stale_ids:
            return 0
        cur.execute(
            "DELETE FROM documents WHERE tenant_id = %s AND id = ANY(%s)",
            (tenant_id, stale_ids),
        )
        deleted = cur.rowcount or 0
        if deleted > 0:
            bump_corpus_version(cur, tenant_id)
    conn.commit()
    logger.info("Pruned %d missing local document(s) for tenant '%s'", deleted, tenant_id)
    return deleted


def compute_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


_TRANSIENT_DB_ERRORS = (
    psycopg.OperationalError,
    psycopg.InterfaceError,
    psycopg.errors.DeadlockDetected,
    psycopg.errors.SerializationFailure,
    PoolTimeout,
)


def ingest_file(
    conn: psycopg.Connection,
    tenant_id: str,
    file_path: Path,
    chunk_config: ChunkingConfig | None = None,
    encoder: TokenEncoder | None = None,
    embedder: Embedder | None = None,
    force: bool = False,
    classification: str = "internal",
    allowed_roles: list[str] | None = None,
    source_uri_override: str | None = None,
    filename_override: str | None = None,
    reraise_transient: bool = False,
) -> IngestFileResult:
    """Ingest a single file idempotently using (tenant_id, source_uri) and SHA-256."""
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string.")
    norm_classification, norm_roles = _normalize_permissions(classification, allowed_roles)
    resolved = file_path.resolve()
    source_uri = source_uri_override or str(resolved)
    filename = filename_override or resolved.name
    file_type = Path(filename).suffix.lower().lstrip(".") or "unknown"

    try:
        content_hash = compute_sha256(resolved)
    except OSError as exc:
        logger.warning("Failed to read '%s' for tenant '%s': %s", source_uri, tenant_id, exc)
        return IngestFileResult(
            path=source_uri,
            status="failed",
            document_id=None,
            error=str(exc),
        )

    with conn.cursor() as cur:
        conflict_where = (
            ""
            if force
            else """
            WHERE documents.status IS DISTINCT FROM 'done'
               OR documents.content_hash IS DISTINCT FROM EXCLUDED.content_hash
               OR documents.classification IS DISTINCT FROM EXCLUDED.classification
               OR documents.allowed_roles IS DISTINCT FROM EXCLUDED.allowed_roles
            """
        )
        cur.execute(
            f"""
            INSERT INTO documents (
                tenant_id,
                source_uri,
                filename,
                file_type,
                content_hash,
                status,
                classification,
                allowed_roles
            )
            VALUES (%s, %s, %s, %s, %s, 'processing', %s, %s)
            ON CONFLICT (tenant_id, source_uri) DO UPDATE
            SET filename = EXCLUDED.filename,
                file_type = EXCLUDED.file_type,
                content_hash = EXCLUDED.content_hash,
                status = 'processing',
                classification = EXCLUDED.classification,
                allowed_roles = EXCLUDED.allowed_roles,
                error_message = NULL,
                updated_at = now()
            {conflict_where}
            RETURNING id
            """,
            (
                tenant_id,
                source_uri,
                filename,
                file_type,
                content_hash,
                norm_classification,
                norm_roles,
            ),
        )
        row = cur.fetchone()
        if row is None:
            cur.execute(
                """
                SELECT id
                FROM documents
                WHERE tenant_id = %s AND source_uri = %s
                """,
                (tenant_id, source_uri),
            )
            doc_id = cur.fetchone()[0]
            conn.commit()
            logger.info("Skipped unchanged document '%s' (id=%s)", filename, doc_id)
            return IngestFileResult(
                path=source_uri,
                status="skipped",
                document_id=doc_id,
            )
        doc_id = row[0]
    conn.commit()

    try:
        extracted = extract_document(resolved)
    except Exception as exc:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error_message = %s,
                    updated_at = now()
                WHERE id = %s
                """,
                (str(exc), doc_id),
            )
        conn.commit()
        logger.warning(
            "Failed to extract '%s' (id=%s, tenant=%s): %s",
            filename,
            doc_id,
            tenant_id,
            exc,
        )
        return IngestFileResult(
            path=source_uri,
            status="failed",
            document_id=doc_id,
            error=str(exc),
        )

    try:
        settings = get_settings()
        cfg = chunk_config or ChunkingConfig(
            strategy=settings.chunk_strategy,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            tokenizer_model=settings.embedding_model,
            version=settings.chunking_version,
        )
        chunks = chunk_document(extracted, config=cfg, encoder=encoder)
        active_embedder = embedder or get_embedder(
            model_name=settings.embedding_model,
            model_version=settings.embedding_version,
        )
        active_embedder.validate_dimensions(settings.embedding_dimensions)
        embeddings = (
            active_embedder.embed_texts([chunk.content for chunk in chunks])
            if chunks
            else []
        )
        doc_metadata = {
            **extracted.metadata,
            "chunking": {
                **cfg.to_metadata(),
                "chunk_count": len(chunks),
            },
            "embedding": {
                "model": active_embedder.model_name,
                "version": active_embedder.model_version,
                "dimensions": active_embedder.dimensions,
            },
        }

        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
            if chunks:
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        document_id,
                        tenant_id,
                        chunk_index,
                        content,
                        token_count,
                        page_start,
                        page_end,
                        section_heading,
                        char_start,
                        char_end,
                        metadata_json,
                        embedding,
                        embedding_model,
                        embedding_version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                    """,
                    [
                        (
                            doc_id,
                            tenant_id,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.token_count,
                            chunk.page_start,
                            chunk.page_end,
                            chunk.section_heading,
                            chunk.char_start,
                            chunk.char_end,
                            json.dumps(chunk.metadata),
                            Vector(vec),
                            active_embedder.model_name,
                            active_embedder.model_version,
                        )
                        for chunk, vec in zip(chunks, embeddings, strict=True)
                    ],
                )
            cur.execute(
                """
                UPDATE documents
                SET status = 'done',
                    error_message = NULL,
                    metadata_json = %s::jsonb,
                    updated_at = now()
                WHERE id = %s
                """,
                (json.dumps(doc_metadata), doc_id),
            )
            bump_corpus_version(cur, tenant_id)
        conn.commit()
    except Exception as exc:
        if reraise_transient and isinstance(exc, _TRANSIENT_DB_ERRORS):
            conn.rollback()
            raise
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error_message = %s,
                    updated_at = now()
                WHERE id = %s
                """,
                (str(exc), doc_id),
            )
        conn.commit()
        logger.warning(
            "Failed to chunk/store '%s' (id=%s, tenant=%s): %s",
            filename,
            doc_id,
            tenant_id,
            exc,
        )
        return IngestFileResult(
            path=source_uri,
            status="failed",
            document_id=doc_id,
            error=str(exc),
        )
    logger.info(
        "Ingested '%s' (id=%s, tenant=%s, chunks=%d)",
        filename,
        doc_id,
        tenant_id,
        len(chunks),
    )
    return IngestFileResult(
        path=source_uri,
        status="done",
        document_id=doc_id,
        chunk_count=len(chunks),
    )


def ingest_directory(
    tenant_id: str,
    path: Path,
    database_url: str | None = None,
    chunk_config: ChunkingConfig | None = None,
    encoder: TokenEncoder | None = None,
    embedder: Embedder | None = None,
    force: bool = False,
    classification: str = "internal",
    allowed_roles: list[str] | None = None,
    prune: bool = False,
) -> IngestSummary:
    """Ingest all files in a directory (or a single file) for a tenant."""
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string.")
    norm_classification, norm_roles = _normalize_permissions(classification, allowed_roles)
    if not path.exists():
        raise FileNotFoundError(f"Ingestion path does not exist: {path}")

    if path.is_file():
        files = [path]
    else:
        files = sorted(
            p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".")
        )

    summary = IngestSummary(tenant_id=tenant_id)
    active_source_uris = {str(p.resolve()) for p in files}
    with get_connection(database_url) as conn:
        for file_path in files:
            result = ingest_file(
                conn,
                tenant_id,
                file_path,
                chunk_config=chunk_config,
                encoder=encoder,
                embedder=embedder,
                force=force,
                classification=norm_classification,
                allowed_roles=norm_roles,
            )
            summary.total += 1
            summary.results.append(result)
            if result.status == "done":
                summary.done += 1
            elif result.status == "skipped":
                summary.skipped += 1
            else:
                summary.failed += 1

        if prune and path.is_dir():
            summary.pruned = prune_missing_local_documents(
                conn,
                tenant_id,
                path,
                active_source_uris,
            )

    return summary
