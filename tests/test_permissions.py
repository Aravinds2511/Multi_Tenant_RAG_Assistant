"""Tests for Step 2.5 permission-aware retrieval (tenant, role, and classification pre-filtering)."""

from pathlib import Path
import uuid

import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.retrieval.vector_search import search_vectors


@pytest.fixture
def isolated_tenants() -> tuple[str, str]:
    """Provide two isolated tenant IDs and clean up their DB rows after the test."""
    apply_migrations()
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"test_a_{suffix}"
    tenant_b = f"test_b_{suffix}"
    yield tenant_a, tenant_b
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
        conn.commit()


def test_cross_tenant_isolation_with_high_top_k(
    tmp_path: Path, isolated_tenants: tuple[str, str]
) -> None:
    tenant_a, tenant_b = isolated_tenants
    dir_a = tmp_path / "tenant_a"
    dir_b = tmp_path / "tenant_b"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "handbook.txt").write_text(
        "Employee Handbook\n\nAll employees must complete annual security training.",
        encoding="utf-8",
    )
    (dir_b / "falcon.txt").write_text(
        "Confidential Memo\n\nProject Falcon budget is $4.2M for Q4 infrastructure.",
        encoding="utf-8",
    )

    assert ingest_directory(tenant_id=tenant_a, path=dir_a).done == 1
    assert ingest_directory(tenant_id=tenant_b, path=dir_b).done == 1

    results_a = search_vectors(
        query="Project Falcon budget",
        tenant_id=tenant_a,
        top_k=100,
    )
    assert all(r.tenant_id == tenant_a for r in results_a)
    assert not any("Falcon" in r.content or "$4.2M" in r.content for r in results_a)

    results_b = search_vectors(
        query="Project Falcon budget",
        tenant_id=tenant_b,
        top_k=5,
    )
    assert len(results_b) == 1
    assert results_b[0].tenant_id == tenant_b
    assert "Project Falcon budget is $4.2M" in results_b[0].content


def test_prefiltering_returns_full_top_k_despite_many_other_tenant_matches(
    tmp_path: Path, isolated_tenants: tuple[str, str]
) -> None:
    tenant_a, tenant_b = isolated_tenants
    dir_a = tmp_path / "tenant_a"
    dir_b = tmp_path / "tenant_b"
    dir_a.mkdir()
    dir_b.mkdir()

    for i in range(45):
        (dir_b / f"b_secret_{i:02d}.txt").write_text(
            f"Incident Response Runbook {i}\n\n"
            "Rotate compromised API keys immediately and revoke active sessions.",
            encoding="utf-8",
        )

    for i in range(3):
        (dir_a / f"a_doc_{i}.txt").write_text(
            f"Tenant A Security Guide {i}\n\n"
            "Rotate compromised API keys and audit session tokens.",
            encoding="utf-8",
        )

    assert ingest_directory(tenant_id=tenant_b, path=dir_b).done == 45
    assert ingest_directory(tenant_id=tenant_a, path=dir_a).done == 3

    results = search_vectors(
        query="Rotate compromised API keys",
        tenant_id=tenant_a,
        top_k=3,
    )
    assert len(results) == 3
    assert all(r.tenant_id == tenant_a for r in results)


def test_role_and_classification_prefiltering(
    tmp_path: Path, isolated_tenants: tuple[str, str]
) -> None:
    tenant_a, _ = isolated_tenants
    public_dir = tmp_path / "public"
    finance_dir = tmp_path / "finance"
    public_dir.mkdir()
    finance_dir.mkdir()

    (public_dir / "general_expenses.txt").write_text(
        "General Expense Policy\n\n"
        "Employees may submit standard meal receipts within 30 days.",
        encoding="utf-8",
    )
    (finance_dir / "exec_comp.txt").write_text(
        "Executive Compensation & M&A Budget\n\n"
        "The confidential acquisition reserve is $18.5M approved by the board.",
        encoding="utf-8",
    )

    assert (
        ingest_directory(
            tenant_id=tenant_a,
            path=public_dir,
            classification="internal",
            allowed_roles=["employee", "engineering", "finance"],
        ).done
        == 1
    )
    assert (
        ingest_directory(
            tenant_id=tenant_a,
            path=finance_dir,
            classification="confidential",
            allowed_roles=["finance"],
        ).done
        == 1
    )

    eng_results = search_vectors(
        query="acquisition reserve budget",
        tenant_id=tenant_a,
        top_k=10,
        user_roles=["engineering"],
    )
    assert not any(r.filename == "exec_comp.txt" for r in eng_results)

    fin_results = search_vectors(
        query="acquisition reserve budget",
        tenant_id=tenant_a,
        top_k=10,
        user_roles=["finance"],
    )
    assert fin_results[0].filename == "exec_comp.txt"
    assert fin_results[0].classification == "confidential"
    assert "finance" in fin_results[0].allowed_roles

    internal_only = search_vectors(
        query="acquisition reserve budget",
        tenant_id=tenant_a,
        top_k=10,
        user_roles=["finance"],
        allowed_classifications=["public", "internal"],
    )
    assert not any(r.filename == "exec_comp.txt" for r in internal_only)


def test_fail_closed_on_missing_tenant_or_empty_permissions(
    isolated_tenants: tuple[str, str],
) -> None:
    tenant_a, _ = isolated_tenants
    with pytest.raises(ValueError, match="tenant_id is required"):
        search_vectors(query="anything", tenant_id="")

    with pytest.raises(ValueError, match="tenant_id is required"):
        search_vectors(query="anything", tenant_id="   ")

    assert search_vectors(query="anything", tenant_id=tenant_a, user_roles=[]) == []
    assert (
        search_vectors(
            query="anything",
            tenant_id=tenant_a,
            allowed_classifications=[],
        )
        == []
    )

    with pytest.raises(SystemExit):
        cli_main(["search", "--query", "anything"])
