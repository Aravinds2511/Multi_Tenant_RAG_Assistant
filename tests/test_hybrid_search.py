"""Tests for Step 2.6 PostgreSQL FTS keyword search and RRF hybrid search."""

from pathlib import Path
import uuid

import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.retrieval.hybrid import reciprocal_rank_fusion, search_hybrid
from rag_assistant.retrieval.keyword_search import search_keywords
from rag_assistant.retrieval.vector_search import SearchResult, search_vectors


@pytest.fixture
def isolated_tenants() -> tuple[str, str]:
    """Provide two isolated tenant IDs and clean up their DB rows after the test."""
    apply_migrations()
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"test_fts_a_{suffix}"
    tenant_b = f"test_fts_b_{suffix}"
    yield tenant_a, tenant_b
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
        conn.commit()


def _make_result(chunk_id: int, score: float = 0.5) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=1,
        tenant_id="t1",
        filename=f"doc_{chunk_id}.txt",
        chunk_index=0,
        content=f"chunk {chunk_id}",
        score=score,
        page_start=None,
        page_end=None,
        section_heading=None,
        metadata={},
    )


def test_reciprocal_rank_fusion_combines_and_deduplicates() -> None:
    # chunk 2 appears at rank 2 in vec and rank 1 in kw -> highest combined RRF
    # chunk 1 appears only at rank 1 in vec
    # chunk 3 appears only at rank 2 in kw
    vec = [_make_result(1, 0.95), _make_result(2, 0.80)]
    kw = [_make_result(2, 0.70), _make_result(3, 0.40)]

    fused = reciprocal_rank_fusion(vec, kw, rrf_k=60, top_k=5)
    assert [r.chunk_id for r in fused] == [2, 1, 3]
    assert pytest.approx(fused[0].score) == (1.0 / 62 + 1.0 / 61)
    assert pytest.approx(fused[1].score) == (1.0 / 61)
    assert pytest.approx(fused[2].score) == (1.0 / 62)

    assert reciprocal_rank_fusion(vec, kw, top_k=0) == []
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion(vec, kw, rrf_k=0)


def test_exact_identifier_surfaces_at_rank_1_via_hybrid(
    tmp_path: Path, isolated_tenants: tuple[str, str]
) -> None:
    tenant_a, _ = isolated_tenants

    # Distractors match semantic intent ("error 409 conflict") without the exact token ERR_409.
    (tmp_path / "oauth_guide.txt").write_text(
        "Error 409 Conflict Guide\n\n"
        "HTTP error 409 occurs when concurrent requests collide. Retry with backoff.",
        encoding="utf-8",
    )
    (tmp_path / "session_guide.txt").write_text(
        "HTTP 409 Error Handling\n\n"
        "Handling 409 conflict errors in distributed clients requires a lock.",
        encoding="utf-8",
    )
    # Target contains the exact identifier ERR_409 diluted among unrelated appendix sections.
    (tmp_path / "error_catalog.txt").write_text(
        "Operations Appendix\n\n"
        "Invoices are archived monthly in cold storage. "
        "Backup snapshots run every six hours across all regions. "
        "ERR_409 indicates an optimistic lock failure. "
        "Support tickets are triaged by severity level.",
        encoding="utf-8",
    )

    assert ingest_directory(tenant_id=tenant_a, path=tmp_path).done == 3

    query = "ERR_409"
    # Pure vector search ranks the semantically focused "Error 409" docs ahead of the diluted appendix.
    vec_results = search_vectors(query=query, tenant_id=tenant_a, top_k=3)
    assert len(vec_results) == 3
    assert vec_results[0].filename != "error_catalog.txt"

    kw_results = search_keywords(query=query, tenant_id=tenant_a, top_k=5)
    assert len(kw_results) >= 1
    assert kw_results[0].filename == "error_catalog.txt"

    # Hybrid surfaces the exact-match document at rank 1 even when pure vector rank is lower.
    hybrid_results = search_hybrid(query=query, tenant_id=tenant_a, top_k=5)
    assert len(hybrid_results) >= 1
    assert hybrid_results[0].filename == "error_catalog.txt"


def test_keyword_and_hybrid_enforce_tenant_and_permission_filters(
    tmp_path: Path, isolated_tenants: tuple[str, str]
) -> None:
    tenant_a, tenant_b = isolated_tenants
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "public_runbook.txt").write_text(
        "Runbook POL-101\n\nStandard incident escalation procedures.",
        encoding="utf-8",
    )
    (dir_a / "finance_only.txt").write_text(
        "Treasury POL-104\n\nReserve allocation POL-104 requires CFO sign-off.",
        encoding="utf-8",
    )
    (dir_b / "tenant_b_secret.txt").write_text(
        "Tenant B POL-104\n\nProject Falcon POL-104 budget is $4.2M.",
        encoding="utf-8",
    )

    assert (
        ingest_directory(
            tenant_id=tenant_a,
            path=dir_a / "public_runbook.txt",
            classification="internal",
            allowed_roles=["employee", "engineering"],
        ).done
        == 1
    )
    assert (
        ingest_directory(
            tenant_id=tenant_a,
            path=dir_a / "finance_only.txt",
            classification="confidential",
            allowed_roles=["finance"],
        ).done
        == 1
    )
    assert (
        ingest_directory(
            tenant_id=tenant_b,
            path=dir_b,
            classification="internal",
            allowed_roles=["employee", "finance"],
        ).done
        == 1
    )

    # Tenant A engineering cannot see finance_only or tenant_b_secret.
    assert (
        search_keywords(
            query="POL-104",
            tenant_id=tenant_a,
            top_k=10,
            user_roles=["engineering"],
        )
        == []
    )
    eng_hybrid = search_hybrid(
        query="POL-104",
        tenant_id=tenant_a,
        top_k=10,
        user_roles=["engineering"],
    )
    assert all(r.tenant_id == tenant_a for r in eng_hybrid)
    assert not any(
        r.filename in {"finance_only.txt", "tenant_b_secret.txt"} for r in eng_hybrid
    )

    # Tenant A finance sees finance_only, never tenant_b_secret.
    fin_kw = search_keywords(
        query="POL-104",
        tenant_id=tenant_a,
        top_k=10,
        user_roles=["finance"],
    )
    assert [r.filename for r in fin_kw] == ["finance_only.txt"]

    fin_hybrid = search_hybrid(
        query="POL-104",
        tenant_id=tenant_a,
        top_k=10,
        user_roles=["finance"],
    )
    assert fin_hybrid[0].filename == "finance_only.txt"
    assert all(r.tenant_id == tenant_a for r in fin_hybrid)

    # Classification filter blocks confidential docs.
    assert (
        search_keywords(
            query="POL-104",
            tenant_id=tenant_a,
            user_roles=["finance"],
            allowed_classifications=["public", "internal"],
        )
        == []
    )

    # Fail-closed on empty roles/classifications or missing tenant.
    assert search_keywords(query="POL-104", tenant_id=tenant_a, user_roles=[]) == []
    assert search_hybrid(query="POL-104", tenant_id=tenant_a, user_roles=[]) == []
    with pytest.raises(ValueError, match="tenant_id is required"):
        search_keywords(query="POL-104", tenant_id="")
    with pytest.raises(ValueError, match="tenant_id is required"):
        search_hybrid(query="POL-104", tenant_id="   ")


def test_cli_search_modes(tmp_path: Path, isolated_tenants: tuple[str, str]) -> None:
    tenant_a, _ = isolated_tenants
    (tmp_path / "controls.txt").write_text(
        "Security Control SC-28\n\nProtect confidentiality of information at rest.",
        encoding="utf-8",
    )
    assert ingest_directory(tenant_id=tenant_a, path=tmp_path).done == 1

    for mode in ("vector", "keyword", "hybrid"):
        exit_code = cli_main(
            [
                "search",
                "--tenant",
                tenant_a,
                "--query",
                "SC-28 confidentiality at rest",
                "--mode",
                mode,
                "--top-k",
                "3",
            ]
        )
        assert exit_code == 0


def test_section_heading_fts_and_candidate_k_validation(
    tmp_path: Path, isolated_tenants: tuple[str, str]
) -> None:
    tenant_a, _ = isolated_tenants
    (tmp_path / "doc.txt").write_text(
        "Standard Policy\n\nAll employees must complete annual training.",
        encoding="utf-8",
    )
    assert ingest_directory(tenant_id=tenant_a, path=tmp_path).done == 1

    # Simulate a sub-chunk whose section_heading contains an identifier absent from content.
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE chunks SET section_heading = 'Section SEC-99' WHERE tenant_id = %s",
                (tenant_a,),
            )
        conn.commit()

    kw_results = search_keywords(query="SEC-99", tenant_id=tenant_a, top_k=5)
    assert len(kw_results) == 1
    assert kw_results[0].section_heading == "Section SEC-99"

    with pytest.raises(ValueError, match="candidate_k"):
        search_hybrid(query="training", tenant_id=tenant_a, candidate_k=0)
