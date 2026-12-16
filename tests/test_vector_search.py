"""Tests for Step 2.4 embeddings and pgvector similarity search."""

import math
from pathlib import Path
import uuid

import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.retrieval.embeddings import get_embedder
from rag_assistant.retrieval.vector_search import search_vectors


@pytest.fixture
def test_tenant() -> str:
    """Provide an isolated tenant ID and clean up its DB rows after the test."""
    apply_migrations()
    tenant_id = f"test_{uuid.uuid4().hex[:8]}"
    yield tenant_id
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant_id,))
        conn.commit()


def test_embedder_produces_normalized_384_dim_vectors() -> None:
    embedder = get_embedder()
    assert embedder.dimensions == 384
    assert embedder.embed_texts([]) == []

    with pytest.raises(ValueError, match="empty query"):
        embedder.embed_query("   ")

    vec = embedder.embed_query("password hashing with Argon2id")
    assert len(vec) == 384
    norm = math.sqrt(sum(x * x for x in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-4)


def test_ingest_populates_embeddings_and_vector_search_ranks_results(
    tmp_path: Path, test_tenant: str
) -> None:
    (tmp_path / "passwords.txt").write_text(
        "Password Storage Policy\n\n"
        "All user passwords must be hashed using Argon2id with a unique per-user salt "
        "and a minimum memory cost of 19 MiB.",
        encoding="utf-8",
    )
    (tmp_path / "travel.txt").write_text(
        "Travel Reimbursement Policy\n\n"
        "Employees may expense up to 75 USD per day for meals while traveling for "
        "approved business conferences.",
        encoding="utf-8",
    )

    summary = ingest_directory(tenant_id=test_tenant, path=tmp_path)
    assert summary.done == 2
    assert summary.failed == 0

    embedder = get_embedder()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*),
                       COUNT(embedding),
                       COUNT(DISTINCT embedding_model),
                       MIN(embedding_model)
                FROM chunks
                WHERE tenant_id = %s
                """,
                (test_tenant,),
            )
            total, with_emb, distinct_models, model_name = cur.fetchone()
    assert total >= 2
    assert with_emb == total
    assert distinct_models == 1
    assert model_name == embedder.model_name

    results = search_vectors(
        query="How should user passwords be hashed?",
        tenant_id=test_tenant,
        top_k=2,
    )
    assert len(results) == 2
    assert results[0].filename == "passwords.txt"
    assert all(0.0 <= r.score <= 1.0 for r in results)
    assert results[0].score >= results[1].score

    exit_code = cli_main(
        [
            "search",
            "--query",
            "meal expense limit during travel",
            "--tenant",
            test_tenant,
            "--top-k",
            "1",
        ]
    )
    assert exit_code == 0
