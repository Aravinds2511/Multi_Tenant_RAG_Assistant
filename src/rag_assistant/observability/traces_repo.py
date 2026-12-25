"""PostgreSQL repository for query_traces persistence and tenant-scoped admin metrics."""

from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
from typing import Any
import uuid

from rag_assistant.db import get_connection

logger = logging.getLogger("rag_assistant.traces")


@dataclass(frozen=True)
class QueryTraceRecord:
    """Row payload inserted into query_traces for each /ask execution."""

    tenant_id: str
    retrieval_mode: str
    question_text: str | None = None
    rewritten_query: str | None = None
    request_id: str | None = None
    user_id: int | None = None
    cache_hit: bool = False
    top_vector_score: float | None = None
    retrieved_chunk_ids: list[int] = field(default_factory=list)
    invalid_citation_ids: list[int] = field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    guardrail_action: str | None = None
    guardrail_reasons: list[str] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    latencies_ms: dict[str, float] = field(default_factory=dict)
    error_message: str | None = None
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))


def insert_query_trace(
    record: QueryTraceRecord,
    *,
    database_url: str | None = None,
    suppress_errors: bool = True,
) -> str:
    """Persist a query trace row and return its trace_id."""
    try:
        with get_connection(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO query_traces (
                        id, request_id, tenant_id, user_id, retrieval_mode,
                        question_text, rewritten_query, cache_hit, top_vector_score,
                        retrieved_chunk_ids, invalid_citation_ids,
                        abstained, abstention_reason,
                        guardrail_action, guardrail_reasons,
                        prompt_tokens, completion_tokens, total_tokens,
                        llm_provider, llm_model, latencies_ms, error_message
                    )
                    VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s,
                        %s, %s,
                        %s, %s,
                        %s, %s, %s,
                        %s, %s, %s::jsonb, %s
                    )
                    """,
                    (
                        record.trace_id,
                        record.request_id,
                        record.tenant_id,
                        record.user_id,
                        record.retrieval_mode,
                        record.question_text,
                        record.rewritten_query,
                        record.cache_hit,
                        record.top_vector_score,
                        record.retrieved_chunk_ids,
                        record.invalid_citation_ids,
                        record.abstained,
                        record.abstention_reason,
                        record.guardrail_action,
                        record.guardrail_reasons,
                        record.prompt_tokens,
                        record.completion_tokens,
                        record.total_tokens,
                        record.llm_provider,
                        record.llm_model,
                        json.dumps(record.latencies_ms),
                        record.error_message,
                    ),
                )
            conn.commit()
    except Exception as exc:
        if not suppress_errors:
            raise
        logger.warning(
            "query_trace_insert_failed",
            extra={"trace_id": record.trace_id, "error": str(exc)},
        )
    return record.trace_id


def get_metrics_summary(
    tenant_id: str,
    *,
    window_hours: int = 24,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Aggregate latency, abstention, cache, token, and error metrics for a tenant."""
    with get_connection(database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*) AS total_queries,
                COALESCE(SUM(CASE WHEN abstained THEN 1 ELSE 0 END), 0) AS abstained_count,
                COALESCE(SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END), 0) AS cache_hit_count,
                COALESCE(SUM(CASE WHEN error_message IS NOT NULL THEN 1 ELSE 0 END), 0) AS error_count,
                COALESCE(SUM(COALESCE(prompt_tokens, 0)), 0) AS prompt_tokens,
                COALESCE(SUM(COALESCE(completion_tokens, 0)), 0) AS completion_tokens,
                COALESCE(SUM(COALESCE(total_tokens, 0)), 0) AS total_tokens,
                COALESCE(SUM(COALESCE(array_length(invalid_citation_ids, 1), 0)), 0) AS invalid_citations,
                percentile_cont(0.5) WITHIN GROUP (
                    ORDER BY (latencies_ms->>'total_ms')::double precision
                ) FILTER (WHERE latencies_ms ? 'total_ms') AS p50_latency_ms,
                percentile_cont(0.95) WITHIN GROUP (
                    ORDER BY (latencies_ms->>'total_ms')::double precision
                ) FILTER (WHERE latencies_ms ? 'total_ms') AS p95_latency_ms
            FROM query_traces
            WHERE tenant_id = %s
              AND created_at >= now() - make_interval(hours => %s)
            """,
            (tenant_id, window_hours),
        )
        row = cur.fetchone()

        cur.execute(
            """
            SELECT COALESCE(abstention_reason, 'unknown'), COUNT(*)
            FROM query_traces
            WHERE tenant_id = %s
              AND abstained = true
              AND created_at >= now() - make_interval(hours => %s)
            GROUP BY 1
            ORDER BY 2 DESC
            """,
            (tenant_id, window_hours),
        )
        abstention_breakdown = {str(reason): int(count) for reason, count in cur.fetchall()}

    total = int(row[0] or 0)
    abstained = int(row[1] or 0)
    cache_hits = int(row[2] or 0)
    errors = int(row[3] or 0)
    return {
        "tenant_id": tenant_id,
        "window_hours": window_hours,
        "total_queries": total,
        "abstained_count": abstained,
        "abstention_rate": round(abstained / total, 4) if total else 0.0,
        "abstention_breakdown": abstention_breakdown,
        "cache_hit_count": cache_hits,
        "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
        "error_count": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "prompt_tokens": int(row[4] or 0),
        "completion_tokens": int(row[5] or 0),
        "total_tokens": int(row[6] or 0),
        "invalid_citation_count": int(row[7] or 0),
        "p50_latency_ms": round(float(row[8]), 2) if row[8] is not None else None,
        "p95_latency_ms": round(float(row[9]), 2) if row[9] is not None else None,
    }


def get_guardrail_summary(
    tenant_id: str,
    *,
    window_hours: int = 24,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Summarize guardrail actions and triggered reasons for a tenant."""
    with get_connection(database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT COALESCE(guardrail_action, 'none'), COUNT(*)
            FROM query_traces
            WHERE tenant_id = %s
              AND created_at >= now() - make_interval(hours => %s)
            GROUP BY 1
            ORDER BY 2 DESC
            """,
            (tenant_id, window_hours),
        )
        by_action = {str(action): int(count) for action, count in cur.fetchall()}

        cur.execute(
            """
            SELECT reason, COUNT(*)
            FROM query_traces,
                 unnest(guardrail_reasons) AS reason
            WHERE tenant_id = %s
              AND created_at >= now() - make_interval(hours => %s)
            GROUP BY 1
            ORDER BY 2 DESC
            """,
            (tenant_id, window_hours),
        )
        by_reason = {str(reason): int(count) for reason, count in cur.fetchall()}

    return {
        "tenant_id": tenant_id,
        "window_hours": window_hours,
        "by_action": by_action,
        "by_reason": by_reason,
    }


def list_recent_traces(
    tenant_id: str,
    *,
    limit: int = 50,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Return recent query traces scoped strictly to tenant_id."""
    with get_connection(database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, request_id, user_id, retrieval_mode, question_text,
                   cache_hit, top_vector_score, retrieved_chunk_ids,
                   invalid_citation_ids, abstained, abstention_reason,
                   guardrail_action, guardrail_reasons,
                   prompt_tokens, completion_tokens, total_tokens,
                   llm_provider, llm_model, latencies_ms, error_message, created_at
            FROM query_traces
            WHERE tenant_id = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (tenant_id, limit),
        )
        rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        created_at: datetime = row[20]
        results.append(
            {
                "id": str(row[0]),
                "request_id": row[1],
                "user_id": int(row[2]) if row[2] is not None else None,
                "retrieval_mode": row[3],
                "question_text": row[4],
                "cache_hit": bool(row[5]),
                "top_vector_score": float(row[6]) if row[6] is not None else None,
                "retrieved_chunk_ids": list(row[7] or []),
                "invalid_citation_ids": list(row[8] or []),
                "abstained": bool(row[9]),
                "abstention_reason": row[10],
                "guardrail_action": row[11],
                "guardrail_reasons": list(row[12] or []),
                "prompt_tokens": int(row[13]) if row[13] is not None else None,
                "completion_tokens": int(row[14]) if row[14] is not None else None,
                "total_tokens": int(row[15]) if row[15] is not None else None,
                "llm_provider": row[16],
                "llm_model": row[17],
                "latencies_ms": dict(row[18] or {}),
                "error_message": row[19],
                "created_at": created_at,
            }
        )
    return results
