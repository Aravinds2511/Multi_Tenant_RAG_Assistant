"""Grounded question answering with citation verification and two-layer abstention."""

from collections.abc import Sequence
from dataclasses import dataclass, field
import re
import time

import psycopg

from rag_assistant.config import get_settings
from rag_assistant.db import get_connection
from rag_assistant.generation.llm_client import (
    LLMClient,
    LLMResult,
    call_llm_with_metadata,
    get_llm_client,
)
from rag_assistant.generation.prompts import (
    ABSTENTION_ANSWER,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from rag_assistant.observability.tracing import trace_span, update_observation
from rag_assistant.retrieval.embeddings import Embedder, get_embedder
from rag_assistant.retrieval.hybrid import reciprocal_rank_fusion
from rag_assistant.retrieval.keyword_search import search_keywords
from rag_assistant.retrieval.query_rewriter import rewrite_query
from rag_assistant.retrieval.reranker import Reranker, get_reranker
from rag_assistant.retrieval.vector_search import SearchResult, search_vectors

_CITATION_PATTERN = re.compile(r"\[chunk:\s*(\d+)\]")


@dataclass(frozen=True)
class Citation:
    """Verified citation pointing back to a retrieved chunk."""

    chunk_id: int
    filename: str
    page_start: int | None
    page_end: int | None
    score: float
    snippet: str


@dataclass(frozen=True)
class QAResponse:
    """Structured grounded QA output."""

    question: str
    tenant_id: str
    answer: str
    citations: tuple[Citation, ...]
    abstained: bool
    retrieval_mode: str
    retrieved_count: int
    invalid_citation_ids: tuple[int, ...] = ()
    retrieved_chunks: tuple[SearchResult, ...] = ()
    abstention_reason: str | None = None
    rewritten_query: str | None = None
    top_vector_score: float | None = None
    latencies_ms: dict[str, float] = field(default_factory=dict)
    llm_result: LLMResult | None = None


def _make_snippet(content: str, max_chars: int = 200) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _is_abstention_text(answer: str) -> bool:
    normalized = answer.strip().lower()
    if not normalized:
        return True
    return ABSTENTION_ANSWER.lower() in normalized


def _extract_and_validate_citations(
    answer: str,
    results_by_id: dict[int, SearchResult],
) -> tuple[str, tuple[Citation, ...], tuple[int, ...]]:
    """Validate [chunk:<id>] references against retrieved chunks and strip invalid IDs."""
    valid_citations: list[Citation] = []
    seen_valid: set[int] = set()
    invalid_ids: list[int] = []
    seen_invalid: set[int] = set()

    def _replace(match: re.Match[str]) -> str:
        cid = int(match.group(1))
        if cid in results_by_id:
            if cid not in seen_valid:
                seen_valid.add(cid)
                res = results_by_id[cid]
                valid_citations.append(
                    Citation(
                        chunk_id=res.chunk_id,
                        filename=res.filename,
                        page_start=res.page_start,
                        page_end=res.page_end,
                        score=res.score,
                        snippet=_make_snippet(res.content),
                    )
                )
            return f"[chunk:{cid}]"
        if cid not in seen_invalid:
            seen_invalid.add(cid)
            invalid_ids.append(cid)
        return ""

    cleaned = _CITATION_PATTERN.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;!?])", r"\1", cleaned).strip()
    return cleaned, tuple(valid_citations), tuple(invalid_ids)


def _retrieve_with_gate(
    question: str,
    tenant_id: str,
    mode: str,
    top_k: int,
    candidate_k: int,
    user_roles: list[str] | None,
    allowed_classifications: list[str] | None,
    embedder: Embedder | None,
    conn: psycopg.Connection,
) -> tuple[list[SearchResult], float | None]:
    if mode == "vector":
        with trace_span("vector_search", {"top_k": top_k}):
            results = search_vectors(
                query=question,
                tenant_id=tenant_id,
                top_k=top_k,
                user_roles=user_roles,
                allowed_classifications=allowed_classifications,
                embedder=embedder,
                conn=conn,
            )
        gate_score = max((r.score for r in results), default=0.0)
        return results, gate_score

    if mode == "keyword":
        with trace_span("fts_search", {"top_k": top_k}):
            results = search_keywords(
                query=question,
                tenant_id=tenant_id,
                top_k=top_k,
                user_roles=user_roles,
                allowed_classifications=allowed_classifications,
                conn=conn,
            )
        return results, None

    if mode == "hybrid":
        if candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer.")
        fetch_k = max(candidate_k, top_k)
        with trace_span("vector_search", {"top_k": fetch_k}):
            vec_results = search_vectors(
                query=question,
                tenant_id=tenant_id,
                top_k=fetch_k,
                user_roles=user_roles,
                allowed_classifications=allowed_classifications,
                embedder=embedder,
                conn=conn,
            )
        with trace_span("fts_search", {"top_k": fetch_k}):
            kw_results = search_keywords(
                query=question,
                tenant_id=tenant_id,
                top_k=fetch_k,
                user_roles=user_roles,
                allowed_classifications=allowed_classifications,
                conn=conn,
            )
        results = reciprocal_rank_fusion(vec_results, kw_results, top_k=top_k)
        # Hybrid scores are RRF values (~0.01-0.03), so gate on top vector cosine similarity.
        gate_score = vec_results[0].score if vec_results else 0.0
        return results, gate_score

    raise ValueError(f"Unsupported retrieval mode: {mode!r}")


def generate_grounded_answer(
    question: str,
    results: Sequence[SearchResult],
    tenant_id: str,
    llm_client: LLMClient,
    retrieval_mode: str = "hybrid",
    gate_score: float | None = None,
    abstention_threshold: float = 0.55,
    require_citations: bool = True,
) -> QAResponse:
    """Run two-layer abstention, LLM generation, and citation verification on retrieved chunks."""
    chunk_tuple = tuple(results)
    if not results:
        return QAResponse(
            question=question,
            tenant_id=tenant_id,
            answer=ABSTENTION_ANSWER,
            citations=(),
            abstained=True,
            retrieval_mode=retrieval_mode,
            retrieved_count=0,
            retrieved_chunks=chunk_tuple,
            abstention_reason="no_results",
            top_vector_score=gate_score,
        )
    if gate_score is not None and gate_score < abstention_threshold:
        return QAResponse(
            question=question,
            tenant_id=tenant_id,
            answer=ABSTENTION_ANSWER,
            citations=(),
            abstained=True,
            retrieval_mode=retrieval_mode,
            retrieved_count=len(results),
            retrieved_chunks=chunk_tuple,
            abstention_reason="low_score",
            top_vector_score=gate_score,
        )

    user_prompt = build_user_prompt(question=question, results=results)
    with trace_span(
        "llm_generation",
        {"retrieval_mode": retrieval_mode},
        as_type="generation",
    ) as gen_obs:
        llm_result = call_llm_with_metadata(llm_client, SYSTEM_PROMPT, user_prompt)
        usage_details: dict[str, int] = {}
        if llm_result.prompt_tokens is not None:
            usage_details["input"] = llm_result.prompt_tokens
        if llm_result.completion_tokens is not None:
            usage_details["output"] = llm_result.completion_tokens
        if llm_result.total_tokens is not None:
            usage_details["total"] = llm_result.total_tokens
        update_observation(
            gen_obs,
            model=llm_result.model or None,
            usage_details=usage_details or None,
            metadata={
                "retrieval_mode": retrieval_mode,
                "provider": llm_result.provider or None,
                "latency_ms": llm_result.latency_ms,
            },
        )
    raw_answer = llm_result.text
    llm_latencies = {"llm_ms": llm_result.latency_ms} if llm_result.latency_ms is not None else {}

    if _is_abstention_text(raw_answer):
        return QAResponse(
            question=question,
            tenant_id=tenant_id,
            answer=ABSTENTION_ANSWER,
            citations=(),
            abstained=True,
            retrieval_mode=retrieval_mode,
            retrieved_count=len(results),
            retrieved_chunks=chunk_tuple,
            abstention_reason="llm_abstained",
            top_vector_score=gate_score,
            latencies_ms=llm_latencies,
            llm_result=llm_result,
        )

    results_by_id = {r.chunk_id: r for r in results}
    cleaned_answer, citations, invalid_ids = _extract_and_validate_citations(
        raw_answer, results_by_id
    )

    if require_citations and not citations:
        return QAResponse(
            question=question,
            tenant_id=tenant_id,
            answer=ABSTENTION_ANSWER,
            citations=(),
            abstained=True,
            retrieval_mode=retrieval_mode,
            retrieved_count=len(results),
            invalid_citation_ids=invalid_ids,
            retrieved_chunks=chunk_tuple,
            abstention_reason="no_valid_citations",
            top_vector_score=gate_score,
            latencies_ms=llm_latencies,
            llm_result=llm_result,
        )

    return QAResponse(
        question=question,
        tenant_id=tenant_id,
        answer=cleaned_answer,
        citations=citations,
        abstained=False,
        retrieval_mode=retrieval_mode,
        retrieved_count=len(results),
        invalid_citation_ids=invalid_ids,
        retrieved_chunks=chunk_tuple,
        top_vector_score=gate_score,
        latencies_ms=llm_latencies,
        llm_result=llm_result,
    )


def answer_question(
    question: str,
    tenant_id: str,
    top_k: int = 8,
    candidate_k: int | None = None,
    mode: str = "hybrid",
    user_roles: list[str] | None = None,
    allowed_classifications: list[str] | None = None,
    abstention_threshold: float | None = None,
    require_citations: bool = True,
    rewrite: bool | None = None,
    rerank: bool | None = None,
    database_url: str | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
    conn: psycopg.Connection | None = None,
) -> QAResponse:
    """Retrieve permission-filtered chunks and generate a grounded, cited answer."""
    settings = get_settings()
    use_rewrite = settings.use_query_rewriter if rewrite is None else rewrite
    use_rerank = settings.use_reranker if rerank is None else rerank
    effective_candidate_k = (
        (settings.rerank_candidate_k if use_rerank else 30)
        if candidate_k is None
        else candidate_k
    )
    threshold = (
        settings.abstention_threshold
        if abstention_threshold is None
        else abstention_threshold
    )
    total_start = time.perf_counter()
    latencies_ms: dict[str, float] = {}
    active_llm = llm_client or get_llm_client(settings)
    active_embedder = embedder or (None if mode == "keyword" else get_embedder())
    active_reranker = reranker or (get_reranker() if use_rerank else None)

    rewritten: str | None = None
    if use_rewrite:
        rw_start = time.perf_counter()
        with trace_span("query_rewrite"):
            search_query = rewrite_query(question, active_llm)
        latencies_ms["query_rewrite_ms"] = round((time.perf_counter() - rw_start) * 1000, 2)
        rewritten = search_query
    else:
        search_query = question
    retrieval_top_k = max(effective_candidate_k, top_k) if use_rerank else top_k

    def _retrieve(active_conn: psycopg.Connection) -> tuple[list[SearchResult], float | None]:
        return _retrieve_with_gate(
            question=search_query,
            tenant_id=tenant_id,
            mode=mode,
            top_k=retrieval_top_k,
            candidate_k=effective_candidate_k,
            user_roles=user_roles,
            allowed_classifications=allowed_classifications,
            embedder=active_embedder,
            conn=active_conn,
        )

    ret_start = time.perf_counter()
    with trace_span("retrieval", {"mode": mode, "top_k": retrieval_top_k}):
        if conn is not None:
            results, gate_score = _retrieve(conn)
        else:
            # Release the DB connection before slow reranking/LLM calls to avoid starving the pool.
            with get_connection(database_url) as managed_conn:
                results, gate_score = _retrieve(managed_conn)
    latencies_ms["retrieval_ms"] = round((time.perf_counter() - ret_start) * 1000, 2)

    top_vector_score = gate_score
    effective_threshold = threshold
    effective_gate = gate_score
    if use_rerank and active_reranker is not None and results:
        rr_start = time.perf_counter()
        with trace_span("rerank", {"candidates": len(results)}):
            results = active_reranker.rerank(question, results, top_k=top_k)
        latencies_ms["rerank_ms"] = round((time.perf_counter() - rr_start) * 1000, 2)
        if (
            abstention_threshold is None
            and settings.reranker_abstention_threshold is not None
        ):
            effective_threshold = settings.reranker_abstention_threshold
            effective_gate = results[0].score if results else 0.0

    response = generate_grounded_answer(
        question=question,
        results=results,
        tenant_id=tenant_id,
        llm_client=active_llm,
        retrieval_mode=mode,
        gate_score=effective_gate,
        abstention_threshold=effective_threshold,
        require_citations=require_citations,
    )
    merged_latencies = {**latencies_ms, **response.latencies_ms}
    merged_latencies["total_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
    return QAResponse(
        question=response.question,
        tenant_id=response.tenant_id,
        answer=response.answer,
        citations=response.citations,
        abstained=response.abstained,
        retrieval_mode=response.retrieval_mode,
        retrieved_count=response.retrieved_count,
        invalid_citation_ids=response.invalid_citation_ids,
        retrieved_chunks=response.retrieved_chunks,
        abstention_reason=response.abstention_reason,
        rewritten_query=rewritten,
        top_vector_score=top_vector_score,
        latencies_ms=merged_latencies,
        llm_result=response.llm_result,
    )
