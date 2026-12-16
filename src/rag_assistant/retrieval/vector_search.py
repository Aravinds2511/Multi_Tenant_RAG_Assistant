"""Vector similarity search over pgvector-indexed chunks."""

from dataclasses import dataclass
from typing import Any

from pgvector import Vector
import psycopg

from rag_assistant.config import get_settings
from rag_assistant.db import get_connection
from rag_assistant.retrieval.embeddings import Embedder, get_embedder


@dataclass(frozen=True)
class SearchResult:
    """A single chunk returned by similarity search."""

    chunk_id: int
    document_id: int
    tenant_id: str
    filename: str
    chunk_index: int
    content: str
    score: float
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    metadata: dict[str, Any]
    classification: str = "internal"
    allowed_roles: tuple[str, ...] = ("employee",)


def search_vectors(
    query: str,
    tenant_id: str,
    top_k: int = 5,
    user_roles: list[str] | None = None,
    allowed_classifications: list[str] | None = None,
    database_url: str | None = None,
    embedder: Embedder | None = None,
    conn: psycopg.Connection | None = None,
) -> list[SearchResult]:
    """Search chunks by cosine similarity with mandatory tenant and permission pre-filtering."""
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id is required for permission-aware search.")
    if top_k <= 0 or not query.strip():
        return []

    normalized_roles: list[str] | None = None
    if user_roles is not None:
        normalized_roles = [r.strip() for r in user_roles if r.strip()]
        if not normalized_roles:
            return []

    normalized_classifications: list[str] | None = None
    if allowed_classifications is not None:
        normalized_classifications = [c.strip().lower() for c in allowed_classifications if c.strip()]
        if not normalized_classifications:
            return []

    settings = get_settings()
    active_embedder = embedder or get_embedder()
    active_embedder.validate_dimensions(settings.embedding_dimensions)

    query_vec = Vector(active_embedder.embed_query(query))

    where_clauses = [
        "c.tenant_id = %s",
        "d.status = 'done'",
        "c.embedding IS NOT NULL",
        "c.embedding_model = %s",
    ]
    params: list[Any] = [query_vec, tenant_id.strip(), active_embedder.model_name]

    if normalized_roles is not None:
        where_clauses.append("d.allowed_roles && %s::text[]")
        params.append(normalized_roles)

    if normalized_classifications is not None:
        where_clauses.append("d.classification = ANY(%s::text[])")
        params.append(normalized_classifications)

    params.extend([query_vec, top_k])

    sql = f"""
        SELECT
            c.id,
            c.document_id,
            c.tenant_id,
            d.filename,
            c.chunk_index,
            c.content,
            1.0 - (c.embedding <=> %s) AS score,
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
        WHERE {' AND '.join(where_clauses)}
        ORDER BY c.embedding <=> %s ASC
        LIMIT %s
    """

    def _run(active_conn: psycopg.Connection) -> list[SearchResult]:
        with active_conn.cursor() as cur:
            if not active_conn.autocommit:
                cur.execute("SET LOCAL hnsw.iterative_scan = strict_order")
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
                score=max(0.0, min(1.0, float(row[6]))),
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
