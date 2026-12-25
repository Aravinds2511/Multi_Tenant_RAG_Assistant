"""Document lifecycle and presigned S3/MinIO upload routes."""

import asyncio
from datetime import datetime
import inspect
import logging
from pathlib import Path
from typing import Any, Literal
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field

from rag_assistant.api.auth import Principal, get_current_user
from rag_assistant.config import get_settings
from rag_assistant.db import get_connection
from rag_assistant.ingestion.pipeline import bump_corpus_version
from rag_assistant.retrieval.permissions import (
    DEFAULT_ALLOWED_ROLES,
    normalize_classification,
    normalize_roles,
)
from rag_assistant.storage.object_store import (
    ALLOWED_CONTENT_TYPES_BY_EXT,
    InvalidUploadError,
    ObjectStore,
    StorageError,
    UploadTooLargeError,
    build_object_key,
    validate_upload_metadata,
)

logger = logging.getLogger("rag_assistant.documents")
router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


class CreateUploadRequest(BaseModel):
    """Request payload for initiating a presigned S3/MinIO document upload."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1, max_length=255)
    file_size_bytes: int = Field(..., ge=1)
    content_type: str | None = Field(default=None, max_length=128)
    classification: str = "internal"
    allowed_roles: list[str] | None = None


class CreateUploadResponse(BaseModel):
    """Presigned PUT upload metadata returned to the client."""

    document_id: int
    upload_url: str
    object_key: str
    content_type: str
    expires_in: int
    required_headers: dict[str, str]


class JobAcceptedResponse(BaseModel):
    """202 Accepted response for async ingestion/reindex requests."""

    document_id: int
    job_id: str
    job_type: Literal["ingest", "reindex"]
    status: Literal["queued"] = "queued"


class DocumentItem(BaseModel):
    """Summary metadata for a stored document."""

    id: int
    tenant_id: str
    filename: str
    file_type: str
    status: str
    storage_backend: str
    object_key: str | None = None
    file_size_bytes: int | None = None
    content_type: str | None = None
    classification: str
    allowed_roles: list[str]
    uploaded_by: int | None = None
    version: int
    chunk_count: int
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentItem):
    """Detailed document metadata with optional short-lived download URL."""

    download_url: str | None = None
    download_url_expires_in: int | None = None


class DocumentListResponse(BaseModel):
    """Paginated list of tenant-scoped documents."""

    items: list[DocumentItem]
    total: int
    limit: int
    offset: int


class ChunkItem(BaseModel):
    """Chunk metadata and text returned by the inspection endpoint."""

    id: int
    chunk_index: int
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str | None = None
    token_count: int
    char_start: int
    char_end: int
    content: str


class ChunkListResponse(BaseModel):
    """Paginated chunk list for a document."""

    document_id: int
    items: list[ChunkItem]
    total: int
    limit: int
    offset: int


class DeleteDocumentResponse(BaseModel):
    """Result of deleting a document and cascading its chunks."""

    document_id: int
    deleted: bool
    corpus_version: int


def _get_object_store(request: Request) -> ObjectStore:
    store = getattr(request.app.state, "object_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Object storage is not configured.",
        )
    return store


def _mark_enqueue_failed(
    job_id: str,
    tenant_id: str,
    document_id: int,
    error_message: str,
    *,
    revert_version: bool = False,
) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'failed',
                    error_message = %s,
                    finished_at = now()
                WHERE id = %s AND tenant_id = %s
                """,
                (error_message, job_id, tenant_id),
            )
            if revert_version:
                cur.execute(
                    """
                    UPDATE documents
                    SET version = GREATEST(1, version - 1),
                        updated_at = now()
                    WHERE id = %s AND tenant_id = %s
                    """,
                    (document_id, tenant_id),
                )
        conn.commit()


async def _enqueue_job(
    request: Request,
    job_id: str,
    force: bool,
    *,
    tenant_id: str,
    document_id: int,
    revert_version: bool = False,
) -> None:
    enqueuer = getattr(request.app.state, "job_enqueuer", None)
    if enqueuer is None:
        await asyncio.to_thread(
            _mark_enqueue_failed,
            job_id,
            tenant_id,
            document_id,
            "Job queue is not configured.",
            revert_version=revert_version,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion job queue is unavailable.",
        )
    try:
        result = enqueuer(job_id, force)
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        logger.warning(
            "job_enqueue_failed",
            extra={"job_id": job_id, "document_id": document_id, "error": str(exc)},
        )
        await asyncio.to_thread(
            _mark_enqueue_failed,
            job_id,
            tenant_id,
            document_id,
            str(exc),
            revert_version=revert_version,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to enqueue ingestion job.",
        ) from exc


def _visibility_where(
    current_user: Principal,
    *,
    alias: str = "d",
) -> tuple[list[str], list[Any]] | None:
    roles = list(current_user.roles)
    classifications = list(current_user.allowed_classifications)
    if not roles or not classifications:
        return None
    clauses = [
        f"{alias}.tenant_id = %s",
        f"{alias}.allowed_roles && %s::text[]",
        f"{alias}.classification = ANY(%s::text[])",
    ]
    params: list[Any] = [current_user.tenant_id, roles, classifications]
    return clauses, params


def _require_modify_permission(doc: DocumentItem, current_user: Principal) -> None:
    """Restrict destructive/reindex actions to tenant admins or the document uploader."""
    if current_user.is_admin:
        return
    if doc.uploaded_by is not None and doc.uploaded_by == current_user.user_id:
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Only tenant admins or the document uploader can modify this document.",
    )


def _escape_ilike(value: str) -> str:
    """Escape SQL LIKE wildcard characters so user input is matched literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_document_item(row: tuple[Any, ...]) -> DocumentItem:
    return DocumentItem(
        id=int(row[0]),
        tenant_id=str(row[1]),
        filename=str(row[2]),
        file_type=str(row[3]),
        status=str(row[4]),
        storage_backend=str(row[5]),
        object_key=row[6],
        file_size_bytes=int(row[7]) if row[7] is not None else None,
        content_type=row[8],
        classification=str(row[9]),
        allowed_roles=list(row[10] or []),
        uploaded_by=int(row[11]) if row[11] is not None else None,
        version=int(row[12]),
        chunk_count=int(row[13]),
        error_message=row[14],
        created_at=row[15],
        updated_at=row[16],
    )


def _fetch_visible_document(
    document_id: int,
    current_user: Principal,
) -> DocumentItem:
    visibility = _visibility_where(current_user)
    if visibility is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    clauses, params = visibility
    clauses.append("d.id = %s")
    params.append(document_id)
    where_sql = " AND ".join(clauses)

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT d.id, d.tenant_id, d.filename, d.file_type, d.status,
                   d.storage_backend, d.object_key, d.file_size_bytes, d.content_type,
                   d.classification, d.allowed_roles, d.uploaded_by, d.version,
                   COUNT(c.id) AS chunk_count,
                   d.error_message, d.created_at, d.updated_at
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id AND c.tenant_id = d.tenant_id
            WHERE {where_sql}
            GROUP BY d.id
            """,
            params,
        )
        row = cur.fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return _row_to_document_item(row)


@router.post(
    "/uploads",
    response_model=CreateUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_upload(
    payload: CreateUploadRequest,
    request: Request,
    current_user: Principal = Depends(get_current_user),
) -> CreateUploadResponse:
    """Validate upload metadata, create a pending document row, and return a presigned PUT URL."""
    settings = get_settings()
    store = _get_object_store(request)

    try:
        sanitized_filename, content_type = validate_upload_metadata(
            filename=payload.filename,
            file_size_bytes=payload.file_size_bytes,
            content_type=payload.content_type,
            max_upload_mb=settings.max_upload_mb,
        )
        norm_classification = normalize_classification(payload.classification)
        if payload.allowed_roles is None:
            norm_roles = list(DEFAULT_ALLOWED_ROLES)
        else:
            norm_roles = normalize_roles(payload.allowed_roles)
            if not norm_roles:
                raise InvalidUploadError("allowed_roles must contain at least one role.")
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if norm_classification not in current_user.allowed_classifications:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot upload documents exceeding your own classification level.",
        )
    if not current_user.is_admin and not set(norm_roles).issubset(set(current_user.roles)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot assign roles exceeding your own permissions.",
        )

    doc_uuid = uuid.uuid4().hex
    object_key = build_object_key(current_user.tenant_id, doc_uuid, sanitized_filename)
    source_uri = f"s3://{store.bucket}/{object_key}"
    file_type = Path(sanitized_filename).suffix.lower().lstrip(".")
    expires_in = settings.s3_presign_expires_seconds

    try:
        upload_url = store.create_presigned_upload_url(
            object_key=object_key,
            content_type=content_type,
            content_length=payload.file_size_bytes,
            expires_in=expires_in,
        )
    except StorageError as exc:
        logger.warning("Presign upload failed", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate presigned upload URL.",
        ) from exc

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    tenant_id, source_uri, filename, file_type, content_hash,
                    status, classification, allowed_roles,
                    storage_backend, object_key, file_size_bytes, content_type,
                    uploaded_by, version
                )
                VALUES (%s, %s, %s, %s, NULL, 'pending', %s, %s, 's3', %s, %s, %s, %s, 1)
                RETURNING id
                """,
                (
                    current_user.tenant_id,
                    source_uri,
                    sanitized_filename,
                    file_type,
                    norm_classification,
                    norm_roles,
                    object_key,
                    payload.file_size_bytes,
                    content_type,
                    current_user.user_id,
                ),
            )
            doc_id = int(cur.fetchone()[0])
        conn.commit()

    return CreateUploadResponse(
        document_id=doc_id,
        upload_url=upload_url,
        object_key=object_key,
        content_type=content_type,
        expires_in=expires_in,
        required_headers={
            "Content-Type": content_type,
            "Content-Length": str(payload.file_size_bytes),
        },
    )


def _verify_and_create_ingest_job(
    document_id: int,
    current_user: Principal,
    store: ObjectStore,
    *,
    max_upload_mb: int,
    max_attempts: int,
) -> tuple[str, bool]:
    """Validate S3 object and create (or return existing active) ingest job row."""
    doc = _fetch_visible_document(document_id, current_user)
    if doc.storage_backend != "s3" or not doc.object_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document is not backed by object storage.",
        )

    try:
        meta = store.head_object(doc.object_key)
    except StorageError as exc:
        logger.warning("head_object failed", extra={"document_id": document_id, "error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to verify uploaded object in storage.",
        ) from exc

    if meta is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Object not found in storage.",
        )
    if meta.content_length <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded object is empty (0 bytes).",
        )
    max_bytes = max_upload_mb * 1024 * 1024
    if meta.content_length > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded object exceeds maximum allowed size of {max_upload_mb} MB.",
        )
    ext = Path(doc.filename).suffix.lower()
    if meta.content_type:
        norm_type = meta.content_type.split(";", 1)[0].strip().lower()
        allowed_types = ALLOWED_CONTENT_TYPES_BY_EXT.get(ext, frozenset())
        if allowed_types and norm_type not in allowed_types:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded Content-Type {norm_type!r} is not allowed for {ext} files.",
            )

    job_id = str(uuid.uuid4())
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status
                FROM documents
                WHERE id = %s AND tenant_id = %s
                FOR UPDATE
                """,
                (document_id, current_user.tenant_id),
            )
            row = cur.fetchone()
            if row is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Document not found.",
                )
            current_status = str(row[0])
            if current_status in {"processing", "done"}:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Document is already in '{current_status}' state; use /reindex to re-process.",
                )

            cur.execute(
                """
                SELECT id
                FROM ingestion_jobs
                WHERE document_id = %s
                  AND tenant_id = %s
                  AND job_type = 'ingest'
                  AND status IN ('queued', 'processing', 'retrying')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (document_id, current_user.tenant_id),
            )
            active_job = cur.fetchone()
            if active_job is not None:
                return str(active_job[0]), True

            cur.execute(
                """
                UPDATE documents
                SET file_size_bytes = %s,
                    updated_at = now()
                WHERE id = %s AND tenant_id = %s
                """,
                (meta.content_length, document_id, current_user.tenant_id),
            )
            cur.execute(
                """
                INSERT INTO ingestion_jobs (
                    id, tenant_id, document_id, requested_by, job_type, status, max_attempts
                )
                VALUES (%s, %s, %s, %s, 'ingest', 'queued', %s)
                """,
                (job_id, current_user.tenant_id, document_id, current_user.user_id, max_attempts),
            )
        conn.commit()
    return job_id, False


@router.post(
    "/{document_id}/complete",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def complete_upload(
    document_id: int,
    request: Request,
    current_user: Principal = Depends(get_current_user),
) -> JobAcceptedResponse:
    """Verify the uploaded object exists in storage and enqueue an ingestion job."""
    settings = get_settings()
    store = _get_object_store(request)
    job_id, already_active = await asyncio.to_thread(
        _verify_and_create_ingest_job,
        document_id,
        current_user,
        store,
        max_upload_mb=settings.max_upload_mb,
        max_attempts=settings.arq_max_attempts,
    )
    if already_active:
        return JobAcceptedResponse(document_id=document_id, job_id=job_id, job_type="ingest")

    await _enqueue_job(
        request,
        job_id,
        False,
        tenant_id=current_user.tenant_id,
        document_id=document_id,
    )
    return JobAcceptedResponse(document_id=document_id, job_id=job_id, job_type="ingest")


@router.get("", response_model=DocumentListResponse)
def list_documents(
    status_filter: Literal["pending", "processing", "done", "failed"] | None = Query(
        default=None, alias="status"
    ),
    classification: str | None = Query(default=None),
    filename: str | None = Query(default=None, min_length=1, max_length=255),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: Principal = Depends(get_current_user),
) -> DocumentListResponse:
    """List documents scoped strictly to the caller's tenant and RBAC permissions."""
    visibility = _visibility_where(current_user)
    if visibility is None:
        return DocumentListResponse(items=[], total=0, limit=limit, offset=offset)
    clauses, params = visibility

    if status_filter is not None:
        clauses.append("d.status = %s")
        params.append(status_filter)
    if classification is not None:
        try:
            norm_class = normalize_classification(classification)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        clauses.append("d.classification = %s")
        params.append(norm_class)
    if filename is not None:
        clauses.append(r"d.filename ILIKE %s ESCAPE '\'")
        params.append(f"%{_escape_ilike(filename.strip())}%")

    where_sql = " AND ".join(clauses)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM documents d WHERE {where_sql}", params)
        total = int(cur.fetchone()[0])

        cur.execute(
            f"""
            SELECT d.id, d.tenant_id, d.filename, d.file_type, d.status,
                   d.storage_backend, d.object_key, d.file_size_bytes, d.content_type,
                   d.classification, d.allowed_roles, d.uploaded_by, d.version,
                   COUNT(c.id) AS chunk_count,
                   d.error_message, d.created_at, d.updated_at
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id AND c.tenant_id = d.tenant_id
            WHERE {where_sql}
            GROUP BY d.id
            ORDER BY d.created_at DESC, d.id DESC
            LIMIT %s OFFSET %s
            """,
            [*params, limit, offset],
        )
        items = [_row_to_document_item(row) for row in cur.fetchall()]

    return DocumentListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: int,
    request: Request,
    current_user: Principal = Depends(get_current_user),
) -> DocumentDetailResponse:
    """Return metadata and a short-lived presigned download URL for a visible document."""
    doc = _fetch_visible_document(document_id, current_user)
    download_url: str | None = None
    expires_in: int | None = None

    if doc.storage_backend == "s3" and doc.object_key:
        store = getattr(request.app.state, "object_store", None)
        if store is not None:
            expires_in = get_settings().s3_presign_expires_seconds
            try:
                download_url = store.create_presigned_download_url(
                    object_key=doc.object_key,
                    filename=doc.filename,
                    expires_in=expires_in,
                )
            except StorageError as exc:
                logger.warning(
                    "Presign download failed",
                    extra={"document_id": document_id, "error": str(exc)},
                )
                download_url = None
                expires_in = None

    return DocumentDetailResponse(
        **doc.model_dump(),
        download_url=download_url,
        download_url_expires_in=expires_in,
    )


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_document_chunks(
    document_id: int,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: Principal = Depends(get_current_user),
) -> ChunkListResponse:
    """Inspect paginated chunks belonging to a visible document."""
    _fetch_visible_document(document_id, current_user)

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = %s AND tenant_id = %s",
            (document_id, current_user.tenant_id),
        )
        total = int(cur.fetchone()[0])

        cur.execute(
            """
            SELECT id, chunk_index, page_start, page_end, section_heading,
                   token_count, char_start, char_end, content
            FROM chunks
            WHERE document_id = %s AND tenant_id = %s
            ORDER BY chunk_index ASC
            LIMIT %s OFFSET %s
            """,
            (document_id, current_user.tenant_id, limit, offset),
        )
        items = [
            ChunkItem(
                id=int(row[0]),
                chunk_index=int(row[1]),
                page_start=row[2],
                page_end=row[3],
                section_heading=row[4],
                token_count=int(row[5]),
                char_start=int(row[6]),
                char_end=int(row[7]),
                content=str(row[8]),
            )
            for row in cur.fetchall()
        ]

    return ChunkListResponse(
        document_id=document_id,
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


def _create_reindex_job(
    document_id: int,
    current_user: Principal,
    *,
    max_attempts: int,
) -> str:
    """Verify modify permission, bump document version, and insert a queued reindex job."""
    doc = _fetch_visible_document(document_id, current_user)
    _require_modify_permission(doc, current_user)
    if doc.storage_backend != "s3" or not doc.object_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only object-storage documents can be reindexed via this endpoint.",
        )

    job_id = str(uuid.uuid4())
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id
                FROM documents
                WHERE id = %s AND tenant_id = %s
                FOR UPDATE
                """,
                (document_id, current_user.tenant_id),
            )
            if cur.fetchone() is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Document not found.",
                )
            cur.execute(
                """
                SELECT 1
                FROM ingestion_jobs
                WHERE document_id = %s
                  AND tenant_id = %s
                  AND status IN ('queued', 'processing', 'retrying')
                LIMIT 1
                """,
                (document_id, current_user.tenant_id),
            )
            if cur.fetchone() is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="An ingestion job is already active for this document.",
                )
            cur.execute(
                """
                UPDATE documents
                SET version = version + 1,
                    updated_at = now()
                WHERE id = %s AND tenant_id = %s
                """,
                (document_id, current_user.tenant_id),
            )
            cur.execute(
                """
                INSERT INTO ingestion_jobs (
                    id, tenant_id, document_id, requested_by, job_type, status, max_attempts
                )
                VALUES (%s, %s, %s, %s, 'reindex', 'queued', %s)
                """,
                (job_id, current_user.tenant_id, document_id, current_user.user_id, max_attempts),
            )
        conn.commit()
    return job_id


@router.post(
    "/{document_id}/reindex",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reindex_document(
    document_id: int,
    request: Request,
    current_user: Principal = Depends(get_current_user),
) -> JobAcceptedResponse:
    """Increment document version and enqueue a forced re-ingestion job."""
    settings = get_settings()
    job_id = await asyncio.to_thread(
        _create_reindex_job,
        document_id,
        current_user,
        max_attempts=settings.arq_max_attempts,
    )
    await _enqueue_job(
        request,
        job_id,
        True,
        tenant_id=current_user.tenant_id,
        document_id=document_id,
        revert_version=True,
    )
    return JobAcceptedResponse(document_id=document_id, job_id=job_id, job_type="reindex")


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(
    document_id: int,
    request: Request,
    current_user: Principal = Depends(get_current_user),
) -> DeleteDocumentResponse:
    """Delete a visible document (cascading chunks & jobs), bump corpus_version, and remove S3 object."""
    doc = _fetch_visible_document(document_id, current_user)
    _require_modify_permission(doc, current_user)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM documents
                WHERE id = %s AND tenant_id = %s
                RETURNING id, storage_backend, object_key
                """,
                (document_id, current_user.tenant_id),
            )
            deleted = cur.fetchone()
            if deleted is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Document not found.",
                )
            corpus_version = bump_corpus_version(cur, current_user.tenant_id)
        conn.commit()

    if doc.storage_backend == "s3" and doc.object_key:
        store = getattr(request.app.state, "object_store", None)
        if store is not None:
            try:
                store.delete_object(doc.object_key)
            except StorageError as exc:
                logger.warning(
                    "document_object_delete_failed",
                    extra={
                        "document_id": document_id,
                        "tenant_id": current_user.tenant_id,
                        "object_key": doc.object_key,
                        "error": str(exc),
                    },
                )

    return DeleteDocumentResponse(
        document_id=document_id,
        deleted=True,
        corpus_version=corpus_version,
    )
