"""Answer-level evaluation metrics: deterministic checks and LLM-as-judge rubric."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import re
from typing import Any

from rag_assistant.generation.llm_client import LLMClient, LLMError
from rag_assistant.generation.prompts import format_evidence_context
from rag_assistant.generation.qa import QAResponse
from rag_assistant.retrieval.vector_search import SearchResult

JUDGE_PASS_THRESHOLD = 4

JUDGE_SYSTEM_PROMPT = """You are a strict RAG answer evaluator.

Evaluate the assistant's answer against the provided <evidence> blocks on two 1-5 rubrics:

1. groundedness (1-5):
   - 5: Every factual claim in the answer is explicitly supported by the <evidence> blocks AND the answer addresses all sub-parts of the question (or explicitly notes which parts are missing from <evidence>).
   - 4: Core facts are supported by <evidence> with minor phrasing/summarization liberties or minor omission.
   - 3: Mostly supported, but includes a minor unsupported detail OR omits a major sub-part of the question without noting the gap.
   - 2: Significant unsupported claims, contradictions with <evidence>, or misses most of the question.
   - 1: Hallucinated, fabricated, or contradicts the <evidence>.

2. citation_support (1-5):
   - 5: Every [chunk:<id>] citation accurately points to a chunk that directly supports that claim.
   - 4: Citations are valid and mostly accurate, with minor imprecision.
   - 3: Some claims lack citations or some cited chunks only weakly support the claim.
   - 2: Multiple mis-cited chunks or missing citations for key claims.
   - 1: Citations are wrong, fabricated, or unrelated to the claims.

Respond ONLY with a single JSON object on one line (no markdown fences, no extra text):
{"groundedness": <int 1-5>, "citation_support": <int 1-5>, "reason": "<one concise sentence>"}"""

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured LLM-as-judge evaluation of a non-abstained answer."""

    groundedness_score: int | None
    citation_support_score: int | None
    groundedness_pass: bool | None
    citation_support_pass: bool | None
    reason: str
    raw_response: str = ""
    error: str | None = None


@dataclass(frozen=True)
class AnswerEvalResult:
    """Combined deterministic and LLM-judge metrics for a single QA response."""

    citation_id_valid: bool
    has_citations: bool
    abstention_correct: bool
    retrieval_hit: bool | None
    failure_stage: str
    judge: JudgeVerdict | None = None


def check_citation_validity(response: QAResponse) -> bool:
    """Return True if there are no invalid citation IDs and all cited IDs were retrieved."""
    if response.invalid_citation_ids:
        return False
    if response.retrieved_chunks:
        retrieved_ids = {chunk.chunk_id for chunk in response.retrieved_chunks}
        return all(citation.chunk_id in retrieved_ids for citation in response.citations)
    return True


def check_abstention_accuracy(response: QAResponse, answerable: bool) -> bool:
    """Return True if abstention matches whether the question is answerable."""
    return response.abstained is (not answerable)


def _parse_score(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Judge field {field_name!r} must be an integer in 1..5.")
    score = int(round(value))
    if not 1 <= score <= 5:
        raise ValueError(f"Judge field {field_name!r} out of range (1..5): {score}")
    return score


def parse_judge_response(raw: str) -> JudgeVerdict:
    """Parse JSON verdict from LLM judge output."""
    match = _JSON_BLOCK_RE.search(raw.strip())
    if not match:
        return JudgeVerdict(
            groundedness_score=None,
            citation_support_score=None,
            groundedness_pass=None,
            citation_support_pass=None,
            reason="",
            raw_response=raw,
            error="No JSON object found in judge response.",
        )

    try:
        payload = json.loads(match.group(0))
        groundedness = _parse_score(payload.get("groundedness"), "groundedness")
        citation_support = _parse_score(payload.get("citation_support"), "citation_support")
    except (json.JSONDecodeError, ValueError) as exc:
        return JudgeVerdict(
            groundedness_score=None,
            citation_support_score=None,
            groundedness_pass=None,
            citation_support_pass=None,
            reason="",
            raw_response=raw,
            error=str(exc),
        )

    reason = str(payload.get("reason", "")).strip()
    return JudgeVerdict(
        groundedness_score=groundedness,
        citation_support_score=citation_support,
        groundedness_pass=groundedness >= JUDGE_PASS_THRESHOLD,
        citation_support_pass=citation_support >= JUDGE_PASS_THRESHOLD,
        reason=reason,
        raw_response=raw,
    )


def judge_answer(
    question: str,
    answer: str,
    retrieved_chunks: Sequence[SearchResult],
    llm_client: LLMClient,
) -> JudgeVerdict:
    """Run the LLM-as-judge rubric on a non-abstained answer."""
    context = format_evidence_context(retrieved_chunks)
    user_prompt = (
        "<evidence_set>\n"
        f"{context}\n"
        "</evidence_set>\n\n"
        f"Question: {question.strip()}\n"
        f"Assistant Answer: {answer.strip()}"
    )
    try:
        raw = llm_client.generate(JUDGE_SYSTEM_PROMPT, user_prompt)
    except LLMError as exc:
        return JudgeVerdict(
            groundedness_score=None,
            citation_support_score=None,
            groundedness_pass=None,
            citation_support_pass=None,
            reason="",
            error=str(exc),
        )
    return parse_judge_response(raw)


def evaluate_qa_response(
    response: QAResponse,
    answerable: bool,
    retrieval_hit: bool | None,
    judge_client: LLMClient | None = None,
) -> AnswerEvalResult:
    """Evaluate a single QAResponse with automated checks and optional LLM judge."""
    citation_valid = check_citation_validity(response)
    has_citations = len(response.citations) > 0
    abstention_ok = check_abstention_accuracy(response, answerable)

    judge: JudgeVerdict | None = None
    if not response.abstained and judge_client is not None and response.retrieved_chunks:
        judge = judge_answer(
            question=response.question,
            answer=response.answer,
            retrieved_chunks=response.retrieved_chunks,
            llm_client=judge_client,
        )

    if not answerable:
        failure_stage = "none" if response.abstained else "generation"
    elif retrieval_hit is False:
        failure_stage = "retrieval"
    elif response.abstained or not citation_valid or not has_citations:
        failure_stage = "generation"
    elif judge is not None and (
        judge.groundedness_pass is False or judge.citation_support_pass is False
    ):
        failure_stage = "generation"
    else:
        failure_stage = "none"

    return AnswerEvalResult(
        citation_id_valid=citation_valid,
        has_citations=has_citations,
        abstention_correct=abstention_ok,
        retrieval_hit=retrieval_hit,
        failure_stage=failure_stage,
        judge=judge,
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def summarize_answer_eval(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-question answer evaluation records into summary metrics."""
    total = len(records)
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    non_abstained = [r for r in records if not r["abstained"]]
    judged = [
        r
        for r in non_abstained
        if r.get("groundedness_score") is not None
        and r.get("citation_support_score") is not None
    ]

    abstention_acc = (
        round(sum(1 for r in records if r["abstention_correct"]) / total, 4)
        if total
        else 0.0
    )
    unanswerable_acc = (
        round(sum(1 for r in unanswerable if r["abstained"]) / len(unanswerable), 4)
        if unanswerable
        else 0.0
    )
    false_abstention = (
        round(sum(1 for r in answerable if r["abstained"]) / len(answerable), 4)
        if answerable
        else 0.0
    )
    citation_validity = (
        round(sum(1 for r in non_abstained if r["citation_id_valid"]) / len(non_abstained), 4)
        if non_abstained
        else 0.0
    )
    answerable_citation_rate = (
        round(
            sum(1 for r in answerable if not r["abstained"] and r["has_citations"])
            / len(answerable),
            4,
        )
        if answerable
        else 0.0
    )
    mean_groundedness = (
        round(sum(r["groundedness_score"] for r in judged) / len(judged), 4)
        if judged
        else None
    )
    mean_citation_support = (
        round(sum(r["citation_support_score"] for r in judged) / len(judged), 4)
        if judged
        else None
    )
    groundedness_pass_rate = (
        round(sum(1 for r in judged if r["groundedness_pass"]) / len(judged), 4)
        if judged
        else None
    )
    citation_support_pass_rate = (
        round(sum(1 for r in judged if r["citation_support_pass"]) / len(judged), 4)
        if judged
        else None
    )

    latencies = [float(r["latency_ms"]) for r in records]
    return {
        "total_questions": total,
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "abstention_accuracy": abstention_acc,
        "unanswerable_abstention_accuracy": unanswerable_acc,
        "false_abstention_rate": false_abstention,
        "citation_validity_rate": citation_validity,
        "answerable_citation_rate": answerable_citation_rate,
        "judged_count": len(judged),
        "mean_groundedness": mean_groundedness,
        "groundedness_pass_rate": groundedness_pass_rate,
        "mean_citation_support": mean_citation_support,
        "citation_support_pass_rate": citation_support_pass_rate,
        "retrieval_failures": sum(1 for r in records if r["failure_stage"] == "retrieval"),
        "generation_failures": sum(1 for r in records if r["failure_stage"] == "generation"),
        "p50_latency_ms": _percentile(latencies, 50.0),
        "p95_latency_ms": _percentile(latencies, 95.0),
    }
