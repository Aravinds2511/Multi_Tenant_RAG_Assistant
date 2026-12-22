"""Tenant-scoped ingestion job status and listing routes."""

from datetime import datetime
from typing import Any, Literal
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from rag_assistant.api.auth import Principal, get_current_user
from rag_assistant.db import get_connection

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


class JobItem(BaseModel):
    """Public representation of an ingestion job."""

    id: str
    tenant_id: str
    document_id: int
    filename: str
    job_type: Literal["ingest", "reindex"]
    status: Literal["queued", "processing", "done", "failed", "retrying"]
    attempts: int
    max_attempts: int
    error_message: str | None = None
    chunk_count: int | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


class JobListResponse(BaseModel):
    """Paginated list of tenant-scoped ingestion jobs."""

    items: list[JobItem]
    total: int
    limit: int
    offset: int


def _visibility_where(current_user: Principal) -> tuple[list[str], list[Any]] | None:
    roles = list(current_user.roles)
    classifications = list(current_user.allowed_classifications)
    if not roles or not classifications:
        return None
    clauses = [
        "j.tenant_id = %s",
        "d.allowed_roles && %s::text[]",
        "d.classification = ANY(%s::text[])",
    ]
    params: list[Any] = [current_user.tenant_id, roles, classifications]
    return clauses, params


def _row_to_job_item(row: tuple[Any, ...]) -> JobItem:
    return JobItem(
        id=str(row[0]),
        tenant_id=str(row[1]),
        document_id=int(row[2]),
        filename=str(row[3]),
        job_type=row[4],
        status=row[5],
        attempts=int(row[6]),
        max_attempts=int(row[7]),
        error_message=row[8],
        chunk_count=int(row[9]) if row[9] is not None else None,
        started_at=row[10],
        finished_at=row[11],
        created_at=row[12],
    )


@router.get("/{job_id}", response_model=JobItem)
def get_job(
    job_id: str,
    current_user: Principal = Depends(get_current_user),
) -> JobItem:
    """Return status for a single tenant- and permission-scoped ingestion job."""
    try:
        parsed_id = str(uuid.UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.") from exc

    visibility = _visibility_where(current_user)
    if visibility is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    clauses, params = visibility
    clauses.append("j.id = %s")
    params.append(parsed_id)
    where_sql = " AND ".join(clauses)

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT j.id, j.tenant_id, j.document_id, d.filename, j.job_type, j.status,
                   j.attempts, j.max_attempts, j.error_message, j.chunk_count,
                   j.started_at, j.finished_at, j.created_at
            FROM ingestion_jobs j
            JOIN documents d ON d.id = j.document_id AND d.tenant_id = j.tenant_id
            WHERE {where_sql}
            """,
            params,
        )
        row = cur.fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return _row_to_job_item(row)


@router.get("", response_model=JobListResponse)
def list_jobs(
    status_filter: Literal["queued", "processing", "done", "failed", "retrying"] | None = Query(
        default=None, alias="status"
    ),
    document_id: int | None = Query(default=None, ge=1),
    job_type: Literal["ingest", "reindex"] | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: Principal = Depends(get_current_user),
) -> JobListResponse:
    """List recent ingestion jobs scoped strictly to the caller's tenant and RBAC."""
    visibility = _visibility_where(current_user)
    if visibility is None:
        return JobListResponse(items=[], total=0, limit=limit, offset=offset)
    clauses, params = visibility

    if status_filter is not None:
        clauses.append("j.status = %s")
        params.append(status_filter)
    if document_id is not None:
        clauses.append("j.document_id = %s")
        params.append(document_id)
    if job_type is not None:
        clauses.append("j.job_type = %s")
        params.append(job_type)

    where_sql = " AND ".join(clauses)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT COUNT(*)
            FROM ingestion_jobs j
            JOIN documents d ON d.id = j.document_id AND d.tenant_id = j.tenant_id
            WHERE {where_sql}
            """,
            params,
        )
        total = int(cur.fetchone()[0])

        cur.execute(
            f"""
            SELECT j.id, j.tenant_id, j.document_id, d.filename, j.job_type, j.status,
                   j.attempts, j.max_attempts, j.error_message, j.chunk_count,
                   j.started_at, j.finished_at, j.created_at
            FROM ingestion_jobs j
            JOIN documents d ON d.id = j.document_id AND d.tenant_id = j.tenant_id
            WHERE {where_sql}
            ORDER BY j.created_at DESC, j.id DESC
            LIMIT %s OFFSET %s
            """,
            [*params, limit, offset],
        )
        items = [_row_to_job_item(row) for row in cur.fetchall()]

    return JobListResponse(items=items, total=total, limit=limit, offset=offset)
