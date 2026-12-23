"""Tests for Step 2.10 answer-level metrics, LLM-as-judge parsing, and eval-answers."""

import json
from pathlib import Path
import uuid

import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.evaluation.answer_metrics import (
    check_abstention_accuracy,
    check_citation_validity,
    evaluate_qa_response,
    judge_answer,
    parse_judge_response,
    summarize_answer_eval,
)
from rag_assistant.evaluation.runner import EvalCase, evaluate_answers
from rag_assistant.generation.llm_client import LLMError, OpenAIClient, get_llm_client
from rag_assistant.generation.prompts import ABSTENTION_ANSWER
from rag_assistant.generation.qa import Citation, QAResponse
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.retrieval.embeddings import get_embedder
from rag_assistant.retrieval.vector_search import SearchResult


def _make_chunk(chunk_id: int, content: str = "MFA is required for VPN.") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=1,
        tenant_id="alpha",
        filename="policy.txt",
        chunk_index=0,
        content=content,
        score=0.85,
        page_start=1,
        page_end=1,
        section_heading="Auth",
        metadata={},
    )


class _FakeJudgeLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_parse_judge_response_valid_fenced_and_invalid() -> None:
    clean = parse_judge_response('{"groundedness": 5, "citation_support": 4, "reason": "All claims supported."}')
    assert clean.groundedness_score == 5
    assert clean.citation_support_score == 4
    assert clean.groundedness_pass is True
    assert clean.citation_support_pass is True
    assert clean.error is None

    fenced = parse_judge_response('```json\n{"groundedness": 3, "citation_support": 2, "reason": "Extrapolated."}\n```')
    assert fenced.groundedness_score == 3
    assert fenced.groundedness_pass is False
    assert fenced.citation_support_pass is False

    bad_json = parse_judge_response("not json at all")
    assert bad_json.groundedness_score is None
    assert bad_json.error is not None

    out_of_range = parse_judge_response('{"groundedness": 7, "citation_support": 4, "reason": "Bad"}')
    assert out_of_range.groundedness_score is None
    assert out_of_range.error is not None


def test_judge_answer_handles_llm_error() -> None:
    llm = _FakeJudgeLLM(LLMError("connection refused"))
    verdict = judge_answer("Q?", "Ans", [_make_chunk(10)], llm)
    assert verdict.groundedness_score is None
    assert verdict.error == "connection refused"


def test_deterministic_checks_and_failure_classification() -> None:
    chunk = _make_chunk(10)
    valid_resp = QAResponse(
        question="Is MFA required?",
        tenant_id="alpha",
        answer="MFA is required for VPN [chunk:10].",
        citations=(Citation(10, "policy.txt", 1, 1, 0.85, "MFA is required for VPN."),),
        abstained=False,
        retrieval_mode="hybrid",
        retrieved_count=1,
        invalid_citation_ids=(),
        retrieved_chunks=(chunk,),
    )
    assert check_citation_validity(valid_resp) is True
    assert check_abstention_accuracy(valid_resp, answerable=True) is True
    assert check_abstention_accuracy(valid_resp, answerable=False) is False

    judge_ok = _FakeJudgeLLM('{"groundedness": 5, "citation_support": 5, "reason": "Exact match."}')
    ev_ok = evaluate_qa_response(valid_resp, answerable=True, retrieval_hit=True, judge_client=judge_ok)
    assert ev_ok.failure_stage == "none"
    assert ev_ok.judge is not None and ev_ok.judge.groundedness_pass is True

    # Retrieval miss -> retrieval failure
    ev_ret_fail = evaluate_qa_response(valid_resp, answerable=True, retrieval_hit=False, judge_client=None)
    assert ev_ret_fail.failure_stage == "retrieval"

    # Unanswerable but did not abstain -> generation failure
    ev_unans_fail = evaluate_qa_response(valid_resp, answerable=False, retrieval_hit=None, judge_client=None)
    assert ev_unans_fail.failure_stage == "generation"
    assert ev_unans_fail.abstention_correct is False

    # Answerable with invalid citation IDs -> invalid citation & generation failure
    bad_cite_resp = QAResponse(
        question="Is MFA required?",
        tenant_id="alpha",
        answer="MFA is required.",
        citations=(),
        abstained=False,
        retrieval_mode="hybrid",
        retrieved_count=1,
        invalid_citation_ids=(999,),
        retrieved_chunks=(chunk,),
    )
    assert check_citation_validity(bad_cite_resp) is False
    ev_gen_fail = evaluate_qa_response(bad_cite_resp, answerable=True, retrieval_hit=True, judge_client=None)
    assert ev_gen_fail.failure_stage == "generation"


def test_summarize_answer_eval() -> None:
    records = [
        {
            "answerable": True,
            "abstained": False,
            "abstention_correct": True,
            "citation_id_valid": True,
            "has_citations": True,
            "groundedness_score": 5,
            "groundedness_pass": True,
            "citation_support_score": 4,
            "citation_support_pass": True,
            "failure_stage": "none",
            "latency_ms": 100.0,
        },
        {
            "answerable": False,
            "abstained": True,
            "abstention_correct": True,
            "citation_id_valid": True,
            "has_citations": False,
            "groundedness_score": None,
            "groundedness_pass": None,
            "citation_support_score": None,
            "citation_support_pass": None,
            "failure_stage": "none",
            "latency_ms": 50.0,
        },
    ]
    summary = summarize_answer_eval(records)
    assert summary["total_questions"] == 2
    assert summary["abstention_accuracy"] == 1.0
    assert summary["unanswerable_abstention_accuracy"] == 1.0
    assert summary["false_abstention_rate"] == 0.0
    assert summary["citation_validity_rate"] == 1.0
    assert summary["mean_groundedness"] == 5.0
    assert summary["mean_citation_support"] == 4.0
    assert summary["retrieval_failures"] == 0
    assert summary["generation_failures"] == 0


def test_evaluate_answers_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    apply_migrations()
    tenant = f"test_ans_eval_{uuid.uuid4().hex[:8]}"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "security.txt").write_text(
        "VPN Policy\n\nHardware security keys are mandatory for production SSH access.",
        encoding="utf-8",
    )

    try:
        assert ingest_directory(tenant_id=tenant, path=corpus_dir).done == 1
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant,))
            cid = cur.fetchone()[0]

        class _SeqLLM:
            def generate(self, system_prompt: str, user_prompt: str) -> str:
                if "strict RAG answer evaluator" in system_prompt:
                    return '{"groundedness": 5, "citation_support": 5, "reason": "Supported."}'
                if "lunch menu" in user_prompt:
                    return ABSTENTION_ANSWER
                return f"Hardware security keys are mandatory for production SSH [chunk:{cid}]."

        cases = [
            EvalCase(
                id="ans_1",
                question="What is mandatory for production SSH access?",
                tenant_id=tenant,
                expected_chunk_ids=(cid,),
                answerable=True,
            ),
            EvalCase(
                id="ans_2",
                question="What is the office lunch menu on Fridays?",
                tenant_id=tenant,
                expected_chunk_ids=(),
                answerable=False,
            ),
        ]
        llm = _SeqLLM()

        with get_connection() as conn:
            report = evaluate_answers(
                cases=cases,
                conn=conn,
                embedder=get_embedder(),
                llm_client=llm,
                abstention_threshold=0.55,
            )

        assert report["summary"]["total_questions"] == 2
        assert report["summary"]["abstention_accuracy"] == 1.0
        assert report["summary"]["mean_groundedness"] == 5.0
        assert report["summary"]["retrieval_failures"] == 0
        assert report["summary"]["generation_failures"] == 0
        assert report["per_query"][1]["answer"] == ABSTENTION_ANSWER

        dataset_path = tmp_path / "dev.jsonl"
        dataset_path.write_text(
            json.dumps(
                {
                    "id": "ans_1",
                    "question": "What is mandatory for production SSH access?",
                    "tenant_id": tenant,
                    "expected_chunk_ids": [cid],
                    "answerable": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        out_path = tmp_path / "answers.json"
        monkeypatch.setattr("rag_assistant.evaluation.runner.get_llm_client", lambda: llm)
        exit_code = cli_main(
            [
                "eval-answers",
                "--dataset",
                str(dataset_path),
                "--out",
                str(out_path),
                "--threshold",
                "0.35",
            ]
        )
        assert exit_code == 0
        assert out_path.exists()
    finally:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
            conn.commit()


def test_openrouter_provider_and_no_circular_import() -> None:
    import rag_assistant.retrieval.embeddings  # noqa: F401
    from rag_assistant.config import Settings

    client = get_llm_client(
        Settings(
            llm_provider="openrouter",
            llm_model="nvidia/nemotron-3-ultra-550b-a55b:free",
            llm_api_key="test-key",
        )
    )
    assert isinstance(client, OpenAIClient)
    assert client.base_url == "https://openrouter.ai/api/v1"
