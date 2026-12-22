"""Admin-only observability metrics, guardrail summary, and trace inspection routes."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from rag_assistant.api.auth import Principal, require_admin
from rag_assistant.observability.traces_repo import (
    get_guardrail_summary,
    get_metrics_summary,
    list_recent_traces,
)

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


class AdminMetricsResponse(BaseModel):
    """Tenant-scoped RAG metrics over a rolling time window."""

    tenant_id: str
    window_hours: int
    total_queries: int
    abstained_count: int
    abstention_rate: float
    abstention_breakdown: dict[str, int]
    cache_hit_count: int
    cache_hit_rate: float
    error_count: int
    error_rate: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    invalid_citation_count: int
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None


class AdminGuardrailsResponse(BaseModel):
    """Tenant-scoped guardrail action and reason counts."""

    tenant_id: str
    window_hours: int
    by_action: dict[str, int]
    by_reason: dict[str, int]


class TraceItem(BaseModel):
    """Public query trace record returned by GET /api/v1/admin/traces."""

    id: str
    request_id: str | None = None
    user_id: int | None = None
    retrieval_mode: str | None = None
    question_text: str | None = None
    cache_hit: bool
    top_vector_score: float | None = None
    retrieved_chunk_ids: list[int]
    invalid_citation_ids: list[int]
    abstained: bool
    abstention_reason: str | None = None
    guardrail_action: str | None = None
    guardrail_reasons: list[str]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    latencies_ms: dict[str, Any]
    error_message: str | None = None
    created_at: datetime


@router.get("/metrics", response_model=AdminMetricsResponse)
def admin_metrics(
    window_hours: int = Query(default=24, ge=1, le=720),
    current_admin: Principal = Depends(require_admin),
) -> AdminMetricsResponse:
    """Return aggregated latency, abstention, cache, token, and error metrics."""
    summary = get_metrics_summary(current_admin.tenant_id, window_hours=window_hours)
    return AdminMetricsResponse(**summary)


@router.get("/guardrails", response_model=AdminGuardrailsResponse)
def admin_guardrails(
    window_hours: int = Query(default=24, ge=1, le=720),
    current_admin: Principal = Depends(require_admin),
) -> AdminGuardrailsResponse:
    """Return guardrail trigger counts for the calling admin's tenant."""
    summary = get_guardrail_summary(current_admin.tenant_id, window_hours=window_hours)
    return AdminGuardrailsResponse(**summary)


@router.get("/traces", response_model=list[TraceItem])
def admin_traces(
    limit: int = Query(default=50, ge=1, le=200),
    current_admin: Principal = Depends(require_admin),
) -> list[TraceItem]:
    """Return recent query traces scoped strictly to the calling admin's tenant."""
    rows = list_recent_traces(current_admin.tenant_id, limit=limit)
    return [TraceItem(**row) for row in rows]
