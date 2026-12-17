"""Tests for Step 2.9 query rewriting, cross-encoder reranking, and ablation."""

from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
import uuid

import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.evaluation.runner import EvalCase, evaluate_ablation, run_ablation
from rag_assistant.generation.llm_client import LLMError
from rag_assistant.generation.qa import answer_question
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.retrieval.embeddings import get_embedder
from rag_assistant.retrieval.query_rewriter import rewrite_query
from rag_assistant.retrieval.reranker import CrossEncoderReranker
from rag_assistant.retrieval.vector_search import SearchResult


def _make_result(chunk_id: int, content: str, score: float = 0.5) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=1,
        tenant_id="alpha",
        filename="doc.txt",
        chunk_index=chunk_id,
        content=content,
        score=score,
        page_start=1,
        page_end=1,
        section_heading="Section",
        metadata={},
    )


class _FakeLLM:
    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _FakeReranker:
    def __init__(self, preferred_substring: str) -> None:
        self.preferred_substring = preferred_substring
        self.queries: list[str] = []

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        self.queries.append(query)
        scored = [
            replace(
                r,
                score=0.95 if self.preferred_substring.lower() in r.content.lower() else 0.10,
            )
            for r in results
        ]
        scored.sort(key=lambda r: (-r.score, r.chunk_id))
        return scored[:top_k]


def test_cross_encoder_reranker_sorts_normalizes_and_truncates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeCrossEncoder:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False) -> list[float]:
            assert len(pairs) == 3
            return [-2.0, 3.0, 0.0]

    monkeypatch.setattr("rag_assistant.retrieval.reranker.CrossEncoder", _FakeCrossEncoder)
    reranker = CrossEncoderReranker(model_name="fake-reranker")

    candidates = [
        _make_result(1, "irrelevant"),
        _make_result(2, "exact match"),
        _make_result(3, "partial match"),
    ]
    reranked = reranker.rerank("test query", candidates, top_k=2)

    assert [r.chunk_id for r in reranked] == [2, 3]
    assert reranked[0].score > 0.9
    assert reranked[1].score == pytest.approx(0.5, abs=1e-6)
    assert reranker.rerank("test query", [], top_k=2) == []
    assert reranker.rerank("   ", candidates, top_k=2) == []
    assert reranker.rerank("test query", candidates, top_k=0) == []


def test_rewrite_query_strips_quotes_and_falls_back_on_error() -> None:
    llm_ok = _FakeLLM('  "NIST SP 800-63B biometric accessibility requirements"  ')
    assert (
        rewrite_query("biometrics accessibility?", llm_client=llm_ok)
        == "NIST SP 800-63B biometric accessibility requirements"
    )

    llm_err = _FakeLLM(LLMError("timeout"))
    assert rewrite_query("original query", llm_client=llm_err) == "original query"

    llm_empty = _FakeLLM("   ")
    assert rewrite_query("original query", llm_client=llm_empty) == "original query"
    assert rewrite_query("   ", llm_client=llm_ok) == "   "

    llm_multiline = _FakeLLM("\n\"Argon2id cost parameters m t p\"\nNote: extra explanation")
    assert rewrite_query("argon2 params", llm_client=llm_multiline) == "Argon2id cost parameters m t p"


def test_post_json_converts_timeout_error_to_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request
    from rag_assistant.generation.llm_client import OllamaClient

    def _timeout_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> object:
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _timeout_urlopen)
    with pytest.raises(LLMError, match="timed out"):
        OllamaClient(model="llama3.1:8b", timeout_seconds=5.0).generate("sys", "usr")


def test_answer_question_wires_rewriter_and_reranker(tmp_path: Path) -> None:
    apply_migrations()
    tenant = f"test_rerank_{uuid.uuid4().hex[:8]}"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "guide.txt").write_text(
        "Access Control Policy\n\n"
        "Multi-factor authentication (MFA) is mandatory for all VPN logins.\n\n"
        "Password rotation occurs every 180 days.",
        encoding="utf-8",
    )

    try:
        assert ingest_directory(tenant_id=tenant, path=corpus_dir).done == 1
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant,))
            cid = cur.fetchone()[0]

        class _SeqLLM:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str]] = []

            def generate(self, system_prompt: str, user_prompt: str) -> str:
                self.calls.append((system_prompt, user_prompt))
                if len(self.calls) == 1:
                    return "Multi-factor authentication MFA VPN login policy"
                return f"MFA is mandatory for VPN logins [chunk:{cid}]."

        seq_llm = _SeqLLM()
        fake_reranker = _FakeReranker(preferred_substring="VPN logins")

        qa = answer_question(
            question="Is MFA needed for VPN?",
            tenant_id=tenant,
            rewrite=True,
            rerank=True,
            reranker=fake_reranker,
            llm_client=seq_llm,
        )
        assert not qa.abstained
        assert [c.chunk_id for c in qa.citations] == [cid]
        assert fake_reranker.queries == ["Is MFA needed for VPN?"]
        assert len(seq_llm.calls) == 2
    finally:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
            conn.commit()


def test_evaluate_ablation_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    apply_migrations()
    tenant = f"test_ablation_{uuid.uuid4().hex[:8]}"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "policy.txt").write_text(
        "Incident Response\n\n"
        "Report security incidents to secops@example.com within 1 hour.",
        encoding="utf-8",
    )

    try:
        assert ingest_directory(tenant_id=tenant, path=corpus_dir).done == 1
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant,))
            cid = cur.fetchone()[0]

        cases = [
            EvalCase(
                id="ab_1",
                question="Where do we report security incidents?",
                tenant_id=tenant,
                expected_chunk_ids=(cid,),
                answerable=True,
            )
        ]
        fake_reranker = _FakeReranker(preferred_substring="secops@example.com")
        fake_llm = _FakeLLM("Report security incidents secops@example.com response time")

        with get_connection() as conn:
            report = evaluate_ablation(
                cases=cases,
                conn=conn,
                embedder=get_embedder(),
                reranker=fake_reranker,
                llm_client=fake_llm,
                k=5,
                candidate_k=20,
            )

        assert set(report["summary"].keys()) == {
            "hybrid_baseline",
            "hybrid_reranker",
            "hybrid_rewriter_reranker",
        }
        assert report["summary"]["hybrid_reranker"]["hit_rate@5"] == 1.0
        assert (
            report["per_query"]["hybrid_rewriter_reranker"][0]["rewritten_query"]
            == "Report security incidents secops@example.com response time"
        )

        dataset_path = tmp_path / "dev.jsonl"
        dataset_path.write_text(
            json.dumps(
                {
                    "id": "ab_1",
                    "question": "Where do we report security incidents?",
                    "tenant_id": tenant,
                    "expected_chunk_ids": [cid],
                    "answerable": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        json_out = tmp_path / "ablation.json"
        md_out = tmp_path / "ablation.md"

        monkeypatch.setattr("rag_assistant.cli.get_reranker", lambda: fake_reranker)
        monkeypatch.setattr(
            "rag_assistant.evaluation.runner.get_reranker", lambda: fake_reranker
        )
        monkeypatch.setattr(
            "rag_assistant.evaluation.runner.get_llm_client", lambda: fake_llm
        )

        exit_code = cli_main(
            [
                "eval-ablation",
                "--dataset",
                str(dataset_path),
                "--out",
                str(json_out),
                "--md-out",
                str(md_out),
            ]
        )
        assert exit_code == 0
        assert json_out.exists()
        assert md_out.exists()
        assert "Hybrid + Reranker" in md_out.read_text(encoding="utf-8")
    finally:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
            conn.commit()


def test_cli_no_rewrite_and_rerank_candidate_k_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from rag_assistant.config import Settings
    from rag_assistant.generation.qa import QAResponse

    captured: dict[str, object] = {}

    monkeypatch.setattr("rag_assistant.cli.apply_migrations", lambda: [])
    monkeypatch.setattr(
        "rag_assistant.cli.get_settings",
        lambda: Settings(use_query_rewriter=True, use_reranker=True, rerank_candidate_k=33),
    )

    def _fake_search_hybrid(**kwargs: object) -> list[SearchResult]:
        captured["search_hybrid"] = kwargs
        return [_make_result(1, "content")]

    monkeypatch.setattr("rag_assistant.cli.search_hybrid", _fake_search_hybrid)
    monkeypatch.setattr("rag_assistant.cli.get_reranker", lambda: _FakeReranker("content"))

    exit_code = cli_main(["search", "--tenant", "alpha", "--query", "test", "--no-rewrite"])
    assert exit_code == 0
    assert captured["search_hybrid"]["query"] == "test"
    assert captured["search_hybrid"]["candidate_k"] == 33
    assert captured["search_hybrid"]["top_k"] == 33

    def _fake_answer_question(**kwargs: object) -> QAResponse:
        captured["ask"] = kwargs
        return QAResponse(
            question=str(kwargs["question"]),
            tenant_id=str(kwargs["tenant_id"]),
            answer="ok [chunk:1]",
            citations=(),
            abstained=False,
            retrieval_mode="hybrid",
            retrieved_count=1,
        )

    monkeypatch.setattr("rag_assistant.cli.answer_question", _fake_answer_question)
    ask_code = cli_main(["ask", "--tenant", "alpha", "--no-rewrite", "test?"])
    assert ask_code == 0
    assert captured["ask"]["rewrite"] is False
