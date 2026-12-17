"""Evaluation runner comparing vector, keyword (FTS), and hybrid RRF retrieval."""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import psycopg

from rag_assistant.db import get_connection
from rag_assistant.evaluation.answer_metrics import (
    evaluate_qa_response,
    summarize_answer_eval,
)
from rag_assistant.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    mrr,
    recall_at_k,
)
from rag_assistant.generation.llm_client import LLMClient, LLMError, get_llm_client
from rag_assistant.generation.qa import answer_question
from rag_assistant.retrieval.embeddings import Embedder, get_embedder
from rag_assistant.retrieval.hybrid import search_hybrid
from rag_assistant.retrieval.keyword_search import search_keywords
from rag_assistant.retrieval.query_rewriter import rewrite_query
from rag_assistant.retrieval.reranker import Reranker, get_reranker
from rag_assistant.retrieval.vector_search import SearchResult, search_vectors

DEFAULT_K_VALUES = (5, 10)


@dataclass(frozen=True)
class EvalCase:
    """A single golden evaluation question with tenant and expected chunk ground truth."""

    id: str
    question: str
    tenant_id: str
    expected_chunk_ids: tuple[int, ...]
    answerable: bool = True
    user_roles: tuple[str, ...] | None = None
    allowed_classifications: tuple[str, ...] | None = None
    query_type: str = "general"
    expected_sources: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def load_eval_cases(dataset_path: Path) -> list[EvalCase]:
    """Load and validate evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            for required in ("id", "question", "tenant_id", "answerable"):
                if required not in row:
                    raise ValueError(
                        f"Missing required field {required!r} at {dataset_path}:{line_num}"
                    )
            case_id = str(row["id"])
            if case_id in seen_ids:
                raise ValueError(
                    f"Duplicate evaluation case id {case_id!r} at {dataset_path}:{line_num}"
                )
            seen_ids.add(case_id)

            if not isinstance(row["answerable"], bool):
                raise ValueError(
                    f"Field 'answerable' must be a boolean for case {case_id!r} "
                    f"at {dataset_path}:{line_num}"
                )

            roles = row.get("user_roles")
            classifications = row.get("allowed_classifications")
            expected_ids = tuple(int(cid) for cid in row.get("expected_chunk_ids", ()))
            expected_sources = tuple(row.get("expected_sources", ()))
            if row["answerable"] and not expected_ids and not expected_sources:
                raise ValueError(
                    f"Answerable case {case_id!r} must define non-empty "
                    "expected_chunk_ids or expected_sources."
                )
            cases.append(
                EvalCase(
                    id=case_id,
                    question=str(row["question"]),
                    tenant_id=str(row["tenant_id"]),
                    expected_chunk_ids=expected_ids,
                    answerable=row["answerable"],
                    user_roles=tuple(roles) if roles is not None else None,
                    allowed_classifications=(
                        tuple(classifications) if classifications is not None else None
                    ),
                    query_type=str(row.get("query_type", "general")),
                    expected_sources=expected_sources,
                )
            )
    return cases


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _source_matches(result: SearchResult, expected: dict[str, Any]) -> bool:
    if result.filename != expected.get("filename"):
        return False
    exp_heading = expected.get("section_heading")
    if exp_heading is not None and result.section_heading != exp_heading:
        return False
    exp_start = expected.get("page_start")
    exp_end = expected.get("page_end")
    if exp_start is not None and exp_end is not None:
        if result.page_start is None or result.page_end is None:
            return False
        if result.page_end < exp_start or result.page_start > exp_end:
            return False
    return True


def _metrics_for_case(
    results: Sequence[SearchResult],
    case: EvalCase,
    k_values: Sequence[int],
    match_mode: str,
) -> dict[str, float]:
    use_sources = match_mode == "source" or not case.expected_chunk_ids
    metrics: dict[str, float] = {}

    if not use_sources:
        retrieved_ids = [r.chunk_id for r in results]
        for k in k_values:
            metrics[f"hit_rate@{k}"] = round(
                hit_rate_at_k(retrieved_ids, case.expected_chunk_ids, k), 4
            )
            metrics[f"recall@{k}"] = round(
                recall_at_k(retrieved_ids, case.expected_chunk_ids, k), 4
            )
            metrics[f"mrr@{k}"] = round(
                mrr(retrieved_ids, case.expected_chunk_ids, k=k), 4
            )
        return metrics

    sources = case.expected_sources
    for k in k_values:
        window = results[:k]
        matched_source_indices: set[int] = set()
        first_hit_rank: int | None = None
        for rank, res in enumerate(window, start=1):
            hit_indices = [
                idx for idx, src in enumerate(sources) if _source_matches(res, src)
            ]
            if hit_indices:
                matched_source_indices.update(hit_indices)
                if first_hit_rank is None:
                    first_hit_rank = rank
        metrics[f"hit_rate@{k}"] = 1.0 if matched_source_indices else 0.0
        metrics[f"recall@{k}"] = (
            round(len(matched_source_indices) / len(sources), 4) if sources else 0.0
        )
        metrics[f"mrr@{k}"] = round(1.0 / first_hit_rank, 4) if first_hit_rank else 0.0
    return metrics


def _summarize_mode(
    per_case_records: list[dict[str, Any]],
    k_values: Sequence[int],
) -> dict[str, float]:
    if not per_case_records:
        summary: dict[str, float] = {}
        for k in k_values:
            summary[f"hit_rate@{k}"] = 0.0
            summary[f"recall@{k}"] = 0.0
            summary[f"mrr@{k}"] = 0.0
        summary["p50_latency_ms"] = 0.0
        summary["p95_latency_ms"] = 0.0
        return summary

    n = len(per_case_records)
    summary = {}
    for k in k_values:
        summary[f"hit_rate@{k}"] = round(
            sum(rec["metrics"][f"hit_rate@{k}"] for rec in per_case_records) / n, 4
        )
        summary[f"recall@{k}"] = round(
            sum(rec["metrics"][f"recall@{k}"] for rec in per_case_records) / n, 4
        )
        summary[f"mrr@{k}"] = round(
            sum(rec["metrics"][f"mrr@{k}"] for rec in per_case_records) / n, 4
        )
    latencies = [float(rec["latency_ms"]) for rec in per_case_records]
    summary["p50_latency_ms"] = _percentile(latencies, 50.0)
    summary["p95_latency_ms"] = _percentile(latencies, 95.0)
    return summary


def evaluate_cases(
    cases: Sequence[EvalCase],
    conn: psycopg.Connection,
    embedder: Embedder,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    candidate_k: int = 20,
    rrf_k: int = 60,
    match_mode: str = "chunk_id",
    dataset_name: str = "<memory>",
) -> dict[str, Any]:
    """Run vector, keyword, and hybrid retrieval over EvalCase items and compute metrics."""
    if match_mode not in ("chunk_id", "source"):
        raise ValueError("match_mode must be 'chunk_id' or 'source'.")
    sorted_ks = tuple(sorted({int(k) for k in k_values}))
    if not sorted_ks or sorted_ks[0] <= 0:
        raise ValueError("k_values must contain positive integers.")
    max_k = sorted_ks[-1]

    answerable_cases = [c for c in cases if c.answerable]
    unanswerable_cases = [c for c in cases if not c.answerable]

    retrievers: dict[str, Callable[[EvalCase], list[SearchResult]]] = {
        "vector": lambda c: search_vectors(
            query=c.question,
            tenant_id=c.tenant_id,
            top_k=max_k,
            user_roles=list(c.user_roles) if c.user_roles is not None else None,
            allowed_classifications=(
                list(c.allowed_classifications)
                if c.allowed_classifications is not None
                else None
            ),
            embedder=embedder,
            conn=conn,
        ),
        "keyword": lambda c: search_keywords(
            query=c.question,
            tenant_id=c.tenant_id,
            top_k=max_k,
            user_roles=list(c.user_roles) if c.user_roles is not None else None,
            allowed_classifications=(
                list(c.allowed_classifications)
                if c.allowed_classifications is not None
                else None
            ),
            conn=conn,
        ),
        "hybrid": lambda c: search_hybrid(
            query=c.question,
            tenant_id=c.tenant_id,
            top_k=max_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            user_roles=list(c.user_roles) if c.user_roles is not None else None,
            allowed_classifications=(
                list(c.allowed_classifications)
                if c.allowed_classifications is not None
                else None
            ),
            embedder=embedder,
            conn=conn,
        ),
    }

    modes_summary: dict[str, dict[str, float]] = {}
    per_query_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode_name, run_fn in retrievers.items():
        records: list[dict[str, Any]] = []
        for case in answerable_cases:
            start = time.perf_counter()
            results = run_fn(case)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            retrieved_ids = [r.chunk_id for r in results]
            metrics = _metrics_for_case(results, case, sorted_ks, match_mode)
            records.append(
                {
                    "id": case.id,
                    "tenant_id": case.tenant_id,
                    "query_type": case.query_type,
                    "question": case.question,
                    "expected_chunk_ids": list(case.expected_chunk_ids),
                    "retrieved_chunk_ids": retrieved_ids,
                    "retrieved_filenames": [r.filename for r in results],
                    "latency_ms": latency_ms,
                    "metrics": metrics,
                }
            )
        per_query_by_mode[mode_name] = records
        modes_summary[mode_name] = _summarize_mode(records, sorted_ks)

    return {
        "dataset": dataset_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(cases),
        "answerable_questions": len(answerable_cases),
        "unanswerable_questions": len(unanswerable_cases),
        "k_values": list(sorted_ks),
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "match_mode": match_mode,
        "summary": modes_summary,
        "per_query": per_query_by_mode,
    }


def run_evaluation(
    dataset_path: Path,
    output_path: Path | None = None,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    candidate_k: int = 20,
    rrf_k: int = 60,
    match_mode: str = "chunk_id",
    database_url: str | None = None,
    embedder: Embedder | None = None,
    conn: psycopg.Connection | None = None,
) -> dict[str, Any]:
    """Load a JSONL evaluation dataset, run retrieval benchmarks, and optionally save JSON."""
    cases = load_eval_cases(dataset_path)
    active_embedder = embedder or get_embedder()

    if conn is not None:
        report = evaluate_cases(
            cases=cases,
            conn=conn,
            embedder=active_embedder,
            k_values=k_values,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            match_mode=match_mode,
            dataset_name=str(dataset_path),
        )
    else:
        with get_connection(database_url) as managed_conn:
            report = evaluate_cases(
                cases=cases,
                conn=managed_conn,
                embedder=active_embedder,
                k_values=k_values,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                match_mode=match_mode,
                dataset_name=str(dataset_path),
            )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _format_ablation_markdown(report: dict[str, Any]) -> str:
    k = report["k"]
    summary = report["summary"]
    base = summary["hybrid_baseline"]
    rerank = summary["hybrid_reranker"]
    both = summary["hybrid_rewriter_reranker"]

    lines = [
        "# Step 2.9 Ablation Report: Query Rewriting & Reranking",
        "",
        f"- **Dataset:** `{report['dataset']}` ({report['answerable_questions']} answerable, "
        f"{report['unanswerable_questions']} unanswerable)",
        f"- **Match Mode:** `{report['match_mode']}` | **k:** `{k}` | **candidate_k:** `{report['candidate_k']}`",
        f"- **Generated:** {report['generated_at']}",
        "",
        "## Comparison",
        "",
        f"| Variant | Hit@{k} | Recall@{k} | MRR@{k} | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "hybrid_baseline": "Hybrid Baseline",
        "hybrid_reranker": "Hybrid + Reranker",
        "hybrid_rewriter_reranker": "Hybrid + Rewriter + Reranker",
    }
    for key, label in labels.items():
        m = summary[key]
        lines.append(
            f"| {label} | {m[f'hit_rate@{k}']:.4f} | {m[f'recall@{k}']:.4f} | "
            f"{m[f'mrr@{k}']:.4f} | {m['p50_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )

    rerank_gain = (rerank[f"mrr@{k}"] - base[f"mrr@{k}"]) + (
        rerank[f"hit_rate@{k}"] - base[f"hit_rate@{k}"]
    )
    rewrite_gain = (both[f"mrr@{k}"] - rerank[f"mrr@{k}"]) + (
        both[f"hit_rate@{k}"] - rerank[f"hit_rate@{k}"]
    )

    lines.extend(["", "## Decision", ""])
    if rerank_gain > 0:
        lines.append(
            f"- **Reranker:** Keep (`Hit@{k}` {base[f'hit_rate@{k}']:.4f} -> {rerank[f'hit_rate@{k}']:.4f}, "
            f"`MRR@{k}` {base[f'mrr@{k}']:.4f} -> {rerank[f'mrr@{k}']:.4f}, "
            f"p95 {base['p95_latency_ms']:.2f}ms -> {rerank['p95_latency_ms']:.2f}ms)."
        )
    else:
        lines.append(
            f"- **Reranker:** Drop / keep optional (no net Hit@{k}/MRR@{k} gain over baseline)."
        )

    if rewrite_gain > 0:
        lines.append(
            f"- **Query Rewriter:** Keep (`Hit@{k}` {rerank[f'hit_rate@{k}']:.4f} -> {both[f'hit_rate@{k}']:.4f}, "
            f"`MRR@{k}` {rerank[f'mrr@{k}']:.4f} -> {both[f'mrr@{k}']:.4f}, "
            f"p95 {rerank['p95_latency_ms']:.2f}ms -> {both['p95_latency_ms']:.2f}ms)."
        )
    else:
        lines.append(
            f"- **Query Rewriter:** Keep disabled by default (adds latency "
            f"p95 {rerank['p95_latency_ms']:.2f}ms -> {both['p95_latency_ms']:.2f}ms without improving Hit@{k}/MRR@{k})."
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_ablation(
    cases: Sequence[EvalCase],
    conn: psycopg.Connection,
    embedder: Embedder,
    reranker: Reranker,
    llm_client: LLMClient,
    k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    match_mode: str = "chunk_id",
    dataset_name: str = "<memory>",
) -> dict[str, Any]:
    """Compare Hybrid Baseline vs. Hybrid+Reranker vs. Hybrid+Rewriter+Reranker."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer.")
    if match_mode not in ("chunk_id", "source"):
        raise ValueError("match_mode must be 'chunk_id' or 'source'.")

    fetch_k = max(candidate_k, k)
    answerable_cases = [c for c in cases if c.answerable]
    unanswerable_cases = [c for c in cases if not c.answerable]

    def _run_hybrid(case: EvalCase, query_text: str, out_k: int) -> list[SearchResult]:
        return search_hybrid(
            query=query_text,
            tenant_id=case.tenant_id,
            top_k=out_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            user_roles=list(case.user_roles) if case.user_roles is not None else None,
            allowed_classifications=(
                list(case.allowed_classifications)
                if case.allowed_classifications is not None
                else None
            ),
            embedder=embedder,
            conn=conn,
        )

    def _variant_baseline(case: EvalCase) -> tuple[list[SearchResult], str | None]:
        return _run_hybrid(case, case.question, k), None

    def _variant_reranker(case: EvalCase) -> tuple[list[SearchResult], str | None]:
        candidates = _run_hybrid(case, case.question, fetch_k)
        return reranker.rerank(case.question, candidates, top_k=k), None

    def _variant_rewriter_reranker(case: EvalCase) -> tuple[list[SearchResult], str | None]:
        rewritten = rewrite_query(case.question, llm_client=llm_client)
        candidates = _run_hybrid(case, rewritten, fetch_k)
        return reranker.rerank(case.question, candidates, top_k=k), rewritten

    variants: dict[str, Callable[[EvalCase], tuple[list[SearchResult], str | None]]] = {
        "hybrid_baseline": _variant_baseline,
        "hybrid_reranker": _variant_reranker,
        "hybrid_rewriter_reranker": _variant_rewriter_reranker,
    }

    summary: dict[str, dict[str, float]] = {}
    per_query: dict[str, list[dict[str, Any]]] = {}

    for variant_name, fn in variants.items():
        records: list[dict[str, Any]] = []
        for case in answerable_cases:
            start = time.perf_counter()
            results, rewritten = fn(case)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            metrics = _metrics_for_case(results, case, (k,), match_mode)
            record: dict[str, Any] = {
                "id": case.id,
                "tenant_id": case.tenant_id,
                "query_type": case.query_type,
                "question": case.question,
                "retrieved_chunk_ids": [r.chunk_id for r in results],
                "latency_ms": latency_ms,
                "metrics": metrics,
            }
            if rewritten is not None:
                record["rewritten_query"] = rewritten
            records.append(record)
        per_query[variant_name] = records
        summary[variant_name] = _summarize_mode(records, (k,))

    return {
        "dataset": dataset_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(cases),
        "answerable_questions": len(answerable_cases),
        "unanswerable_questions": len(unanswerable_cases),
        "k": k,
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "match_mode": match_mode,
        "summary": summary,
        "per_query": per_query,
    }


def run_ablation(
    dataset_path: Path,
    output_path: Path | None = None,
    markdown_path: Path | None = None,
    k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    match_mode: str = "chunk_id",
    database_url: str | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
    conn: psycopg.Connection | None = None,
) -> dict[str, Any]:
    """Run Step 2.9 ablation on a JSONL dataset and optionally write JSON and Markdown reports."""
    cases = load_eval_cases(dataset_path)
    active_embedder = embedder or get_embedder()
    active_reranker = reranker or get_reranker()
    active_llm = llm_client or get_llm_client()

    if conn is not None:
        report = evaluate_ablation(
            cases=cases,
            conn=conn,
            embedder=active_embedder,
            reranker=active_reranker,
            llm_client=active_llm,
            k=k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            match_mode=match_mode,
            dataset_name=str(dataset_path),
        )
    else:
        with get_connection(database_url) as managed_conn:
            report = evaluate_ablation(
                cases=cases,
                conn=managed_conn,
                embedder=active_embedder,
                reranker=active_reranker,
                llm_client=active_llm,
                k=k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                match_mode=match_mode,
                dataset_name=str(dataset_path),
            )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(_format_ablation_markdown(report), encoding="utf-8")

    return report


def _check_retrieval_hit(
    case: EvalCase,
    retrieved_chunks: Sequence[SearchResult],
    match_mode: str,
) -> bool | None:
    if not case.answerable:
        return None
    if match_mode == "source" or not case.expected_chunk_ids:
        return any(
            _source_matches(res, src)
            for res in retrieved_chunks
            for src in case.expected_sources
        )
    expected = set(case.expected_chunk_ids)
    return any(res.chunk_id in expected for res in retrieved_chunks)


def evaluate_answers(
    cases: Sequence[EvalCase],
    conn: psycopg.Connection,
    embedder: Embedder,
    llm_client: LLMClient,
    judge_client: LLMClient | None = None,
    top_k: int = 5,
    candidate_k: int | None = None,
    mode: str = "hybrid",
    abstention_threshold: float | None = None,
    rewrite: bool | None = None,
    rerank: bool | None = None,
    reranker: Reranker | None = None,
    use_judge: bool = True,
    match_mode: str = "chunk_id",
    dataset_name: str = "<memory>",
    show_progress: bool = False,
) -> dict[str, Any]:
    """Run full QA pipeline on EvalCase items and evaluate answers, citations, and abstention."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if match_mode not in ("chunk_id", "source"):
        raise ValueError("match_mode must be 'chunk_id' or 'source'.")

    active_judge = (judge_client or llm_client) if use_judge else None
    records: list[dict[str, Any]] = []
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        if show_progress:
            print(f"[{idx}/{total}] {case.id} ...", flush=True)
        start = time.perf_counter()
        try:
            response = answer_question(
                question=case.question,
                tenant_id=case.tenant_id,
                top_k=top_k,
                candidate_k=candidate_k,
                mode=mode,
                user_roles=list(case.user_roles) if case.user_roles is not None else None,
                allowed_classifications=(
                    list(case.allowed_classifications)
                    if case.allowed_classifications is not None
                    else None
                ),
                abstention_threshold=abstention_threshold,
                rewrite=rewrite,
                rerank=rerank,
                embedder=embedder,
                reranker=reranker,
                llm_client=llm_client,
                conn=conn,
            )
        except LLMError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            records.append(
                {
                    "id": case.id,
                    "tenant_id": case.tenant_id,
                    "query_type": case.query_type,
                    "question": case.question,
                    "answerable": case.answerable,
                    "abstained": True,
                    "abstention_correct": False,
                    "retrieval_hit": None,
                    "failure_stage": "generation",
                    "expected_chunk_ids": list(case.expected_chunk_ids),
                    "retrieved_chunk_ids": [],
                    "retrieved_sources": [],
                    "cited_chunk_ids": [],
                    "invalid_citation_ids": [],
                    "citation_id_valid": False,
                    "has_citations": False,
                    "groundedness_score": None,
                    "groundedness_pass": None,
                    "citation_support_score": None,
                    "citation_support_pass": None,
                    "judge_reason": "",
                    "judge_error": None,
                    "qa_error": str(exc),
                    "answer": "",
                    "latency_ms": latency_ms,
                }
            )
            continue
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        retrieval_hit = _check_retrieval_hit(case, response.retrieved_chunks, match_mode)
        eval_res = evaluate_qa_response(
            response=response,
            answerable=case.answerable,
            retrieval_hit=retrieval_hit,
            judge_client=active_judge,
        )
        judge = eval_res.judge
        records.append(
            {
                "id": case.id,
                "tenant_id": case.tenant_id,
                "query_type": case.query_type,
                "question": case.question,
                "answerable": case.answerable,
                "abstained": response.abstained,
                "abstention_correct": eval_res.abstention_correct,
                "retrieval_hit": eval_res.retrieval_hit,
                "failure_stage": eval_res.failure_stage,
                "expected_chunk_ids": list(case.expected_chunk_ids),
                "retrieved_chunk_ids": [c.chunk_id for c in response.retrieved_chunks],
                "retrieved_sources": [
                    {
                        "chunk_id": c.chunk_id,
                        "filename": c.filename,
                        "score": round(c.score, 4),
                    }
                    for c in response.retrieved_chunks
                ],
                "cited_chunk_ids": [c.chunk_id for c in response.citations],
                "invalid_citation_ids": list(response.invalid_citation_ids),
                "citation_id_valid": eval_res.citation_id_valid,
                "has_citations": eval_res.has_citations,
                "groundedness_score": judge.groundedness_score if judge else None,
                "groundedness_pass": judge.groundedness_pass if judge else None,
                "citation_support_score": judge.citation_support_score if judge else None,
                "citation_support_pass": judge.citation_support_pass if judge else None,
                "judge_reason": judge.reason if judge else "",
                "judge_error": judge.error if judge else None,
                "answer": response.answer,
                "latency_ms": latency_ms,
            }
        )

    return {
        "dataset": dataset_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "match_mode": match_mode,
        "use_judge": use_judge,
        "summary": summarize_answer_eval(records),
        "per_query": records,
    }


def run_answer_evaluation(
    dataset_path: Path,
    output_path: Path | None = None,
    top_k: int = 5,
    candidate_k: int | None = None,
    mode: str = "hybrid",
    abstention_threshold: float | None = None,
    rewrite: bool | None = None,
    rerank: bool | None = None,
    use_judge: bool = True,
    match_mode: str = "chunk_id",
    database_url: str | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
    judge_client: LLMClient | None = None,
    conn: psycopg.Connection | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Load a JSONL dataset, run full QA answer evaluation, and optionally save JSON."""
    cases = load_eval_cases(dataset_path)
    active_embedder = embedder or get_embedder()
    active_llm = llm_client or get_llm_client()

    if conn is not None:
        report = evaluate_answers(
            cases=cases,
            conn=conn,
            embedder=active_embedder,
            llm_client=active_llm,
            judge_client=judge_client,
            top_k=top_k,
            candidate_k=candidate_k,
            mode=mode,
            abstention_threshold=abstention_threshold,
            rewrite=rewrite,
            rerank=rerank,
            reranker=reranker,
            use_judge=use_judge,
            match_mode=match_mode,
            dataset_name=str(dataset_path),
            show_progress=show_progress,
        )
    else:
        with get_connection(database_url) as managed_conn:
            report = evaluate_answers(
                cases=cases,
                conn=managed_conn,
                embedder=active_embedder,
                llm_client=active_llm,
                judge_client=judge_client,
                top_k=top_k,
                candidate_k=candidate_k,
                mode=mode,
                abstention_threshold=abstention_threshold,
                rewrite=rewrite,
                rerank=rerank,
                reranker=reranker,
                use_judge=use_judge,
                match_mode=match_mode,
                dataset_name=str(dataset_path),
                show_progress=show_progress,
            )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running retrieval evaluation."""
    parser = argparse.ArgumentParser(description="Run retrieval evaluation on a JSONL dataset.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dev_set.jsonl"),
        help="Path to evaluation JSONL file (default: eval/dev_set.jsonl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/reports/baseline.json"),
        help="Path to write JSON evaluation report (default: eval/reports/baseline.json).",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Cutoff values for Hit Rate@k, Recall@k, and MRR@k (default: 5 10).",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate count per retriever for hybrid RRF (default: 20).",
    )
    parser.add_argument(
        "--match-mode",
        choices=["chunk_id", "source"],
        default="chunk_id",
        help="Ground-truth matching mode: chunk_id (default) or source.",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.out,
        k_values=args.k,
        candidate_k=args.candidate_k,
        match_mode=args.match_mode,
    )
    print(
        f"Evaluated {report['answerable_questions']} answerable "
        f"({report['unanswerable_questions']} unanswerable) questions from {args.dataset}:"
    )
    for mode, metrics in report["summary"].items():
        formatted = "  ".join(f"{name}={val:.4f}" for name, val in metrics.items())
        print(f"  {mode:7s} -> {formatted}")
    print(f"Report saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
