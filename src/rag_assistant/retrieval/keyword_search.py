"""PostgreSQL Full-Text Search (FTS) over permission-filtered chunks."""

from typing import Any

import psycopg

from rag_assistant.db import get_connection
from rag_assistant.retrieval.permissions import build_permission_filters
from rag_assistant.retrieval.vector_search import SearchResult


def search_keywords(
    query: str,
    tenant_id: str,
    top_k: int = 5,
    user_roles: list[str] | None = None,
    allowed_classifications: list[str] | None = None,
    database_url: str | None = None,
    conn: psycopg.Connection | None = None,
) -> list[SearchResult]:
    """Search chunks using PostgreSQL FTS with mandatory tenant and permission pre-filtering."""
    if top_k <= 0 or not query.strip():
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id is required for permission-aware search.")
        return []

    perm = build_permission_filters(
        tenant_id=tenant_id,
        user_roles=user_roles,
        allowed_classifications=allowed_classifications,
    )
    if perm is None:
        return []
    perm_clauses, perm_params = perm

    where_clauses = [
        *perm_clauses,
        "c.content_tsv @@ q",
    ]
    params: list[Any] = [query.strip(), *perm_params, top_k]

    sql = f"""
        WITH ts_query AS (
            SELECT websearch_to_tsquery('english', %s) AS q
        )
        SELECT
            c.id,
            c.document_id,
            c.tenant_id,
            d.filename,
            c.chunk_index,
            c.content,
            ts_rank_cd(c.content_tsv, q) AS score,
            c.page_start,
            c.page_end,
            c.section_heading,
            c.metadata_json,
            d.classification,
            d.allowed_roles
        FROM chunks c
        JOIN documents d
          ON d.id = c.document_id
         AND d.tenant_id = c.tenant_id
        CROSS JOIN ts_query
        WHERE {' AND '.join(where_clauses)}
        ORDER BY score DESC, c.id ASC
        LIMIT %s
    """

    def _run(active_conn: psycopg.Connection) -> list[SearchResult]:
        with active_conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            SearchResult(
                chunk_id=row[0],
                document_id=row[1],
                tenant_id=row[2],
                filename=row[3],
                chunk_index=row[4],
                content=row[5],
                score=float(row[6]),
                page_start=row[7],
                page_end=row[8],
                section_heading=row[9],
                metadata=row[10] or {},
                classification=row[11],
                allowed_roles=tuple(row[12] or ()),
            )
            for row in rows
        ]

    if conn is not None:
        return _run(conn)

    with get_connection(database_url) as managed_conn:
        return _run(managed_conn)
