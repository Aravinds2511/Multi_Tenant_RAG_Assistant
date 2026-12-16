"""Tests for Step 2.7 retrieval evaluation metrics, datasets, and runner."""

import json
from pathlib import Path
import uuid

import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.evaluation.retrieval_metrics import hit_rate_at_k, mrr, recall_at_k
from rag_assistant.evaluation.runner import load_eval_cases, run_evaluation
from rag_assistant.ingestion.pipeline import ingest_directory

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_retrieval_metrics_basic_and_edge_cases() -> None:
    retrieved = [10, 20, 30, 40, 50]
    expected = [20, 40]

    assert hit_rate_at_k(retrieved, expected, k=1) == 0.0
    assert hit_rate_at_k(retrieved, expected, k=2) == 1.0
    assert hit_rate_at_k(retrieved, expected, k=5) == 1.0

    assert recall_at_k(retrieved, expected, k=1) == 0.0
    assert recall_at_k(retrieved, expected, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, expected, k=4) == pytest.approx(1.0)

    assert mrr(retrieved, expected, k=1) == 0.0
    assert mrr(retrieved, expected, k=5) == pytest.approx(0.5)
    assert mrr(retrieved, [10]) == pytest.approx(1.0)
    assert mrr([], expected) == 0.0
    assert hit_rate_at_k(retrieved, [], k=5) == 0.0
    assert recall_at_k(retrieved, [], k=5) == 0.0

    with pytest.raises(ValueError, match="k must be a positive integer"):
        hit_rate_at_k(retrieved, expected, k=0)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        recall_at_k(retrieved, expected, k=-1)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        mrr(retrieved, expected, k=0)


def test_golden_datasets_structure_and_disjoint_splits() -> None:
    dev_path = REPO_ROOT / "eval" / "dev_set.jsonl"
    test_path = REPO_ROOT / "eval" / "test_set.jsonl"

    dev_cases = load_eval_cases(dev_path)
    test_cases = load_eval_cases(test_path)

    assert 25 <= len(dev_cases) <= 30
    assert 15 <= len(test_cases) <= 20

    dev_unanswerable = sum(1 for c in dev_cases if not c.answerable)
    test_unanswerable = sum(1 for c in test_cases if not c.answerable)
    assert dev_unanswerable / len(dev_cases) >= 0.15
    assert test_unanswerable / len(test_cases) >= 0.15

    dev_ids = {c.id for c in dev_cases}
    test_ids = {c.id for c in test_cases}
    assert dev_ids.isdisjoint(test_ids)

    dev_chunks = {cid for c in dev_cases for cid in c.expected_chunk_ids}
    test_chunks = {cid for c in test_cases for cid in c.expected_chunk_ids}
    assert dev_chunks.isdisjoint(test_chunks)
    assert any(len(c.expected_chunk_ids) > 1 for c in dev_cases)


def test_load_eval_cases_validation(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        json.dumps({"id": "d1", "question": "q1", "tenant_id": "a", "answerable": False})
        + "\n"
        + json.dumps({"id": "d1", "question": "q2", "tenant_id": "a", "answerable": False})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_eval_cases(dup_file)

    bad_bool_file = tmp_path / "bad_bool.jsonl"
    bad_bool_file.write_text(
        json.dumps({"id": "b1", "question": "q1", "tenant_id": "a", "answerable": "false"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="boolean"):
        load_eval_cases(bad_bool_file)


def test_runner_and_cli_eval_retrieval(tmp_path: Path) -> None:
    apply_migrations()
    tenant = f"test_eval_{uuid.uuid4().hex[:8]}"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "auth.txt").write_text(
        "Token Refresh Policy POL-204\n\n"
        "Refresh tokens must be rotated on every use and revoked on reuse detection.",
        encoding="utf-8",
    )
    (corpus_dir / "backup.txt").write_text(
        "Database Backup Schedule\n\n"
        "Nightly snapshots are encrypted with AES-256 and retained for 30 days.",
        encoding="utf-8",
    )

    try:
        assert ingest_directory(tenant_id=tenant, path=corpus_dir).done == 2
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, d.filename
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.tenant_id = %s
                ORDER BY d.filename
                """,
                (tenant,),
            )
            chunk_by_file = {fn: cid for cid, fn in cur.fetchall()}

        dataset_path = tmp_path / "mini_eval.jsonl"
        rows = [
            {
                "id": "q1",
                "question": "POL-204 refresh token rotation",
                "tenant_id": tenant,
                "expected_chunk_ids": [chunk_by_file["auth.txt"]],
                "answerable": True,
                "query_type": "exact",
            },
            {
                "id": "q2",
                "question": "How long are database backup snapshots retained?",
                "tenant_id": tenant,
                "expected_chunk_ids": [chunk_by_file["backup.txt"]],
                "answerable": True,
                "query_type": "semantic",
            },
            {
                "id": "q3",
                "question": "What is the office Wi-Fi password?",
                "tenant_id": tenant,
                "expected_chunk_ids": [],
                "answerable": False,
                "query_type": "out_of_domain",
            },
        ]
        dataset_path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )

        out_path = tmp_path / "reports" / "mini.json"
        report = run_evaluation(dataset_path=dataset_path, output_path=out_path, k_values=(1, 5))
        assert out_path.exists()
        assert report["total_questions"] == 3
        assert report["answerable_questions"] == 2
        assert report["unanswerable_questions"] == 1
        assert report["summary"]["hybrid"]["hit_rate@5"] == 1.0
        assert report["summary"]["hybrid"]["mrr@5"] == 1.0
        assert report["summary"]["hybrid"]["p50_latency_ms"] >= 0.0
        assert report["summary"]["hybrid"]["p95_latency_ms"] >= report["summary"]["hybrid"]["p50_latency_ms"]
        assert "latency_ms" in report["per_query"]["hybrid"][0]

        source_dataset = tmp_path / "source_eval.jsonl"
        source_dataset.write_text(
            json.dumps(
                {
                    "id": "sq1",
                    "question": "POL-204 refresh token rotation",
                    "tenant_id": tenant,
                    "expected_chunk_ids": [],
                    "expected_sources": [{"filename": "auth.txt"}],
                    "answerable": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        source_report = run_evaluation(
            dataset_path=source_dataset, k_values=(5,), match_mode="source"
        )
        assert source_report["summary"]["hybrid"]["hit_rate@5"] == 1.0
        assert source_report["summary"]["hybrid"]["recall@5"] == 1.0

        cli_out = tmp_path / "reports" / "cli_mini.json"
        exit_code = cli_main(
            [
                "eval-retrieval",
                "--dataset",
                str(dataset_path),
                "--out",
                str(cli_out),
                "--k",
                "5",
            ]
        )
        assert exit_code == 0
        assert cli_out.exists()
    finally:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
            conn.commit()
