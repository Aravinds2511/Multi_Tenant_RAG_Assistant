"""Tests for Step 2.2 document extraction, normalization, and idempotent ingestion."""

from pathlib import Path
import uuid

import docx
import pymupdf
import pytest

from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.extractors import normalize_text
from rag_assistant.ingestion.pipeline import ingest_directory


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

    # Both 0-byte files share the same SHA-256 hash, so content-hash deduplication
    # stores 1 row for (tenant_id, content_hash) in `documents`.
    assert len(rows) == 1
    _filename, status, error_message = rows[0]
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
