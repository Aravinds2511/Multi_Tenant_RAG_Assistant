"""Tests for Step 2.2 document extraction, normalization, and idempotent ingestion."""

from pathlib import Path
import uuid

import docx
import pymupdf
import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.extractors import extract_document, normalize_text
from rag_assistant.ingestion.pipeline import compute_sha256, ingest_directory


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


def _create_sample_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def _create_sample_docx(path: Path, text: str) -> None:
    document = docx.Document()
    document.add_paragraph(text)
    document.save(path)


def test_normalize_text_cleans_null_bytes_and_hyphenation() -> None:
    raw = "Hello\x00   world!\r\nThis is bro-\nken across lines.\n\n\n\nNext para."
    cleaned = normalize_text(raw)
    assert "\x00" not in cleaned
    assert "broken across lines." in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned == "Hello world!\nThis is broken across lines.\n\nNext para."


def test_empty_files_fail_gracefully(tmp_path: Path, test_tenant: str) -> None:
    (tmp_path / "empty.txt").write_bytes(b"")
    (tmp_path / "empty.pdf").write_bytes(b"")

    summary = ingest_directory(tenant_id=test_tenant, path=tmp_path)

    assert summary.total == 2
    assert summary.failed == 2
    assert summary.done == 0

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT filename, status, error_message FROM documents WHERE tenant_id = %s",
                (test_tenant,),
            )
            rows = cur.fetchall()

    assert len(rows) == 2
    for _filename, status, error_message in rows:
        assert status == "failed"
        assert error_message and "empty" in error_message.lower()


def test_corrupted_files_fail_without_crashing_batch(
    tmp_path: Path, test_tenant: str
) -> None:
    (tmp_path / "corrupt.pdf").write_bytes(b"not a real pdf binary \x89PNG\x00\xff")
    (tmp_path / "corrupt.docx").write_bytes(b"corrupted zip bytes 12345")
    (tmp_path / "valid.txt").write_text("Valid policy content.", encoding="utf-8")

    summary = ingest_directory(tenant_id=test_tenant, path=tmp_path)

    assert summary.total == 3
    assert summary.failed == 2
    assert summary.done == 1


def test_unsupported_extensions_fail(tmp_path: Path, test_tenant: str) -> None:
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "program.exe").write_bytes(b"MZ\x90\x00")

    summary = ingest_directory(tenant_id=test_tenant, path=tmp_path)

    assert summary.total == 3
    assert summary.failed == 3
    assert all(
        res.error and "unsupported" in res.error.lower() for res in summary.results
    )


def test_ingestion_is_idempotent(tmp_path: Path, test_tenant: str) -> None:
    (tmp_path / "notes.txt").write_text("Plain text policy.", encoding="utf-8")
    (tmp_path / "guide.md").write_text("# Heading\nMarkdown content.", encoding="utf-8")
    _create_sample_pdf(
        tmp_path / "sample.pdf",
        "This is a valid PDF document with enough characters for extraction.",
    )
    _create_sample_docx(tmp_path / "sample.docx", "Sample DOCX policy paragraph.")

    first = ingest_directory(tenant_id=test_tenant, path=tmp_path)
    assert first.total == 4
    assert first.done == 4
    assert first.skipped == 0
    assert first.failed == 0

    second = ingest_directory(tenant_id=test_tenant, path=tmp_path)
    assert second.total == 4
    assert second.done == 0
    assert second.skipped == 4
    assert second.failed == 0

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM documents WHERE tenant_id = %s",
                (test_tenant,),
            )
            count = cur.fetchone()[0]

    assert count == 4


def test_docx_tables_merged_cells_and_order(tmp_path: Path) -> None:
    doc_path = tmp_path / "ordered.docx"
    document = docx.Document()
    document.add_paragraph("Intro paragraph")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Merged Header"
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(1, 0).text = "Key"
    table.cell(1, 1).text = "Value"
    document.add_paragraph("Closing paragraph")
    document.save(doc_path)

    extracted = extract_document(doc_path)
    text = extracted.full_text

    assert text.count("Merged Header") == 1
    intro_pos = text.index("Intro paragraph")
    table_pos = text.index("Key | Value")
    closing_pos = text.index("Closing paragraph")
    assert intro_pos < table_pos < closing_pos


def test_partial_scanned_pdf_records_empty_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "partial_scan.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one has plenty of selectable text for extraction.")
    doc.new_page()  # blank / scanned page 2
    doc.save(pdf_path)
    doc.close()

    extracted = extract_document(pdf_path)
    assert extracted.metadata["page_count"] == 2
    assert extracted.metadata["empty_or_scanned_pages"] == [2]


def test_cp1252_text_decoding(tmp_path: Path) -> None:
    txt_path = tmp_path / "windows.txt"
    content = "Budget: €100 — “approved”"
    txt_path.write_bytes(content.encode("cp1252"))

    extracted = extract_document(txt_path)
    assert extracted.full_text == content


def test_modified_file_updates_existing_document_row(
    tmp_path: Path, test_tenant: str
) -> None:
    policy_path = tmp_path / "policy.md"
    policy_path.write_text("# Policy v1\nInitial content.", encoding="utf-8")
    hash_v1 = compute_sha256(policy_path)

    first = ingest_directory(tenant_id=test_tenant, path=tmp_path)
    assert first.done == 1

    policy_path.write_text("# Policy v2\nUpdated content.", encoding="utf-8")
    hash_v2 = compute_sha256(policy_path)
    assert hash_v1 != hash_v2

    second = ingest_directory(tenant_id=test_tenant, path=tmp_path)
    assert second.done == 1
    assert second.skipped == 0

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT content_hash, status FROM documents WHERE tenant_id = %s",
                (test_tenant,),
            )
            rows = cur.fetchall()

    assert rows == [(hash_v2, "done")]


def test_cli_returns_nonzero_when_any_file_fails(
    tmp_path: Path, test_tenant: str
) -> None:
    (tmp_path / "bad.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    exit_code = cli_main(["ingest", "--tenant", test_tenant, "--path", str(tmp_path)])
    assert exit_code == 1
