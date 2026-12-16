"""Hybrid search combining pgvector similarity and PostgreSQL FTS via Reciprocal Rank Fusion."""

from collections.abc import Sequence
from dataclasses import replace

import psycopg

from rag_assistant.db import get_connection
from rag_assistant.retrieval.embeddings import Embedder
from rag_assistant.retrieval.keyword_search import search_keywords
from rag_assistant.retrieval.permissions import build_permission_filters
from rag_assistant.retrieval.vector_search import SearchResult, search_vectors


def reciprocal_rank_fusion(
    *ranked_lists: Sequence[SearchResult],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[SearchResult]:
    """Fuse multiple ranked SearchResult lists using Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if top_k <= 0:
        return []

    scores: dict[int, float] = {}
    representative: dict[int, SearchResult] = {}

    for results in ranked_lists:
        for rank, result in enumerate(results, start=1):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if result.chunk_id not in representative:
                representative[result.chunk_id] = result

    ordered_ids = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [replace(representative[cid], score=scores[cid]) for cid in ordered_ids[:top_k]]


def search_hybrid(
    query: str,
    tenant_id: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    user_roles: list[str] | None = None,
    allowed_classifications: list[str] | None = None,
    database_url: str | None = None,
    embedder: Embedder | None = None,
    conn: psycopg.Connection | None = None,
) -> list[SearchResult]:
    """Run permission-filtered vector + keyword search and fuse rankings with RRF."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer.")
    if top_k <= 0 or not query.strip():
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id is required for permission-aware search.")
        return []

    if build_permission_filters(
        tenant_id=tenant_id,
        user_roles=user_roles,
        allowed_classifications=allowed_classifications,
    ) is None:
        return []

    fetch_k = max(candidate_k, top_k)

    def _run(active_conn: psycopg.Connection) -> list[SearchResult]:
        vec_results = search_vectors(
            query=query,
            tenant_id=tenant_id,
            top_k=fetch_k,
            user_roles=user_roles,
            allowed_classifications=allowed_classifications,
            embedder=embedder,
            conn=active_conn,
        )
        kw_results = search_keywords(
            query=query,
            tenant_id=tenant_id,
            top_k=fetch_k,
            user_roles=user_roles,
            allowed_classifications=allowed_classifications,
            conn=active_conn,
        )
        return reciprocal_rank_fusion(vec_results, kw_results, rrf_k=rrf_k, top_k=top_k)

    if conn is not None:
        return _run(conn)

    with get_connection(database_url) as managed_conn:
        return _run(managed_conn)
