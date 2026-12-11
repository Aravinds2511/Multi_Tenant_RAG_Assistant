"""Tests for Step 2.3 chunking strategies, offsets, metadata, and DB tenant integrity."""

from pathlib import Path
import uuid

import docx
import psycopg
import pytest

from rag_assistant.cli import main as cli_main
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.chunking import (
    ChunkingConfig,
    WhitespaceTokenizer,
    chunk_document,
)
from rag_assistant.ingestion.extractors import ExtractedDocument, PageText, extract_document
from rag_assistant.ingestion.pipeline import ingest_directory


@pytest.fixture
def test_tenant() -> str:
    """Provide an isolated tenant ID and clean up its DB rows after the test."""
    apply_migrations()
    tenant_id = f"test_chunk_{uuid.uuid4().hex[:8]}"
    yield tenant_id
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant_id,))
        conn.commit()


def _make_doc(pages: list[str], file_type: str = "txt") -> ExtractedDocument:
    page_objs = [PageText(page_number=i + 1, text=p) for i, p in enumerate(pages)]
    full_text = "\n\n".join(p.text for p in page_objs if p.text)
    return ExtractedDocument(
        file_type=file_type,
        pages=page_objs,
        full_text=full_text,
        metadata={"page_count": len(page_objs)},
    )


def test_empty_or_whitespace_document_returns_no_chunks() -> None:
    doc = ExtractedDocument(
        file_type="txt",
        pages=[PageText(page_number=1, text="   \n\n  ")],
        full_text="   \n\n  ",
        metadata={},
    )
    tok = WhitespaceTokenizer()
    for strategy in ("fixed", "structure"):
        chunks = chunk_document(
            doc,
            config=ChunkingConfig(strategy=strategy, chunk_size=20, overlap=5),
            encoder=tok,
        )
        assert chunks == []


def test_fixed_chunking_offsets_overlap_and_no_dropped_text() -> None:
    words = [f"w{i}" for i in range(45)]
    text = " ".join(words)
    doc = _make_doc([text])
    tok = WhitespaceTokenizer()
    cfg = ChunkingConfig(strategy="fixed", chunk_size=15, overlap=5)

    chunks = chunk_document(doc, config=cfg, encoder=tok)
    assert len(chunks) >= 3

    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.content == doc.full_text[chunk.char_start : chunk.char_end]
        assert 1 <= chunk.token_count <= cfg.chunk_size

    # Verify overlap continuity and full coverage (no gaps).
    covered_words: list[str] = []
    for i, chunk in enumerate(chunks):
        chunk_words = chunk.content.split()
        if i == 0:
            covered_words.extend(chunk_words)
        else:
            prev_words = chunks[i - 1].content.split()
            overlap_words = [w for w in prev_words[-cfg.overlap :] if w in chunk_words]
            assert len(overlap_words) > 0
            assert chunks[i].char_start < chunks[i - 1].char_end
            # Append only non-overlapping suffix.
            first_new_idx = len(overlap_words)
            covered_words.extend(chunk_words[first_new_idx:])

    assert covered_words == words


def test_cross_page_span_tracking() -> None:
    p1 = " ".join(f"p1_{i}" for i in range(12))
    p2 = " ".join(f"p2_{i}" for i in range(12))
    p3 = " ".join(f"p3_{i}" for i in range(12))
    doc = _make_doc([p1, p2, p3], file_type="pdf")
    tok = WhitespaceTokenizer()
    cfg = ChunkingConfig(strategy="fixed", chunk_size=20, overlap=4)

    chunks = chunk_document(doc, config=cfg, encoder=tok)
    assert any(
        c.page_start is not None
        and c.page_end is not None
        and c.page_end > c.page_start
        for c in chunks
    )
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3


def test_structure_chunking_heading_hierarchy_and_docx(tmp_path: Path) -> None:
    docx_path = tmp_path / "policy.docx"
    d = docx.Document()
    d.add_heading("Authentication", level=1)
    d.add_paragraph("All users must authenticate before accessing internal resources.")
    d.add_heading("Password Rules", level=2)
    d.add_paragraph("Passwords must be at least 14 characters long.")
    d.add_heading("Session Expiration", level=1)
    d.add_paragraph("Idle sessions expire after 15 minutes.")
    d.save(docx_path)

    extracted = extract_document(docx_path)
    tok = WhitespaceTokenizer()
    chunks = chunk_document(
        extracted,
        config=ChunkingConfig(strategy="structure", chunk_size=100, overlap=10),
        encoder=tok,
    )

    headings = [c.section_heading for c in chunks]
    assert "Authentication" in headings
    assert "Authentication > Password Rules" in headings
    assert "Session Expiration" in headings
    for c in chunks:
        assert c.content == extracted.full_text[c.char_start : c.char_end]


def test_tables_and_numbered_lists_preserved() -> None:
    md_text = (
        "# Access Matrix\n\n"
        "| Role | Read | Write |\n"
        "| --- | --- | --- |\n"
        "| Admin | Yes | Yes |\n"
        "| Viewer | Yes | No |\n\n"
        "1. Request access via ticket.\n"
        "2. Manager approves request.\n"
        "3. Security audits quarterly."
    )
    doc = _make_doc([md_text], file_type="md")
    tok = WhitespaceTokenizer()
    chunks = chunk_document(
        doc,
        config=ChunkingConfig(strategy="structure", chunk_size=30, overlap=5),
        encoder=tok,
    )

    table_chunks = [c for c in chunks if "| Role | Read | Write |" in c.content]
    assert len(table_chunks) == 1
    assert "| Viewer | Yes | No |" in table_chunks[0].content

    joined = "\n".join(c.content for c in chunks)
    assert "1. Request access via ticket." in joined
    assert "3. Security audits quarterly." in joined


def test_long_words_oversized_paragraph_and_unicode() -> None:
    long_url = "https://example.com/" + ("a" * 300)
    para = (
        f"Café — résumé “quoted” 🔒 {long_url} "
        + " ".join(f"token{i}" for i in range(60))
    )
    doc = _make_doc([para])
    tok = WhitespaceTokenizer()

    for strategy in ("fixed", "structure"):
        cfg = ChunkingConfig(strategy=strategy, chunk_size=15, overlap=3)
        chunks = chunk_document(doc, config=cfg, encoder=tok)
        assert len(chunks) >= 3
        for c in chunks:
            assert c.content == doc.full_text[c.char_start : c.char_end]
            assert c.token_count <= cfg.chunk_size


def test_deterministic_chunking() -> None:
    text = "# Section A\n\n" + " ".join(f"word{i}" for i in range(80))
    doc = _make_doc([text], file_type="md")
    tok = WhitespaceTokenizer()
    cfg = ChunkingConfig(strategy="structure", chunk_size=25, overlap=5)

    first = chunk_document(doc, config=cfg, encoder=tok)
    second = chunk_document(doc, config=cfg, encoder=tok)
    assert first == second


def test_pipeline_persists_chunks_and_enforces_tenant_fk(
    tmp_path: Path, test_tenant: str
) -> None:
    doc_file = tmp_path / "guide.md"
    doc_file.write_text("# Intro\n\nFirst version of the security guide.", encoding="utf-8")

    tok = WhitespaceTokenizer()
    cfg = ChunkingConfig(strategy="structure", chunk_size=50, overlap=10)
    summary = ingest_directory(
        tenant_id=test_tenant,
        path=tmp_path,
        chunk_config=cfg,
        encoder=tok,
    )
    assert summary.done == 1
    doc_id = summary.results[0].document_id
    assert doc_id is not None
    assert summary.results[0].chunk_count >= 1

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_index, content, tenant_id FROM chunks WHERE document_id = %s",
                (doc_id,),
            )
            rows = cur.fetchall()
            assert len(rows) == summary.results[0].chunk_count
            assert all(r[2] == test_tenant for r in rows)

            # Tenant integrity check: mismatched tenant_id must fail FK constraint.
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                cur.execute(
                    """
                    INSERT INTO chunks (
                        document_id, tenant_id, chunk_index, content, token_count, char_start, char_end
                    )
                    VALUES (%s, %s, 999, 'bad tenant', 2, 0, 10)
                    """,
                    (doc_id, "other_tenant"),
                )
        conn.rollback()

    # Modifying file and re-ingesting replaces stale chunks cleanly.
    doc_file.write_text(
        "# Intro\n\nUpdated content.\n\n# Details\n\nSecond section.",
        encoding="utf-8",
    )
    summary2 = ingest_directory(
        tenant_id=test_tenant,
        path=tmp_path,
        chunk_config=cfg,
        encoder=tok,
    )
    assert summary2.done == 1
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT content FROM chunks WHERE document_id = %s ORDER BY chunk_index",
                (doc_id,),
            )
            contents = [r[0] for r in cur.fetchall()]
    assert any("Updated content." in c for c in contents)
    assert not any("First version" in c for c in contents)


def test_heading_followed_immediately_by_table_stays_in_one_chunk() -> None:
    md_text = (
        "# Role Matrix\n"
        "| Role | Access |\n"
        "| --- | --- |\n"
        "| Admin | Full |\n"
        "| User | Read |\n\n"
        "Follow-up paragraph after table."
    )
    doc = _make_doc([md_text], file_type="md")
    tok = WhitespaceTokenizer()
    chunks = chunk_document(
        doc,
        config=ChunkingConfig(strategy="structure", chunk_size=25, overlap=5),
        encoder=tok,
    )

    table_chunks = [c for c in chunks if "| Role | Access |" in c.content]
    assert len(table_chunks) == 1
    assert "| User | Read |" in table_chunks[0].content


def test_chained_and_oversized_headings_avoid_orphan_chunks() -> None:
    # Chained headings: # H1 -> ## H2 -> ### H3 -> body
    md_text = (
        "# H1\n\n"
        "## H2\n\n"
        "### H3\n\n"
        "Body text under H3.\n\n"
        "## Oversized\n\n"
        + " ".join(f"w{i}" for i in range(40))
    )
    doc = _make_doc([md_text], file_type="md")
    tok = WhitespaceTokenizer()
    chunks = chunk_document(
        doc,
        config=ChunkingConfig(strategy="structure", chunk_size=20, overlap=4),
        encoder=tok,
    )

    assert "Body text under H3." in chunks[0].content
    assert "# H1" in chunks[0].content
    assert chunks[0].section_heading == "H1 > H2 > H3"
    # Oversized section should not emit a tiny orphan "## Oversized" chunk.
    oversized_chunks = [c for c in chunks if c.section_heading == "H1 > Oversized"]
    assert len(oversized_chunks) >= 2
    assert len(oversized_chunks[0].content.split()) > 5


def test_single_pipe_prose_not_treated_as_table_while_docx_table_is(tmp_path: Path) -> None:
    prose = "Use cmd1 | cmd2 or status 'pending' | 'done' in shell."
    doc = _make_doc([prose], file_type="md")
    tok = WhitespaceTokenizer()
    chunks = chunk_document(
        doc,
        config=ChunkingConfig(strategy="structure", chunk_size=50, overlap=5),
        encoder=tok,
    )
    assert len(chunks) == 1
    assert chunks[0].content == prose

    docx_path = tmp_path / "two_col.docx"
    d = docx.Document()
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Col1"
    tbl.cell(0, 1).text = "Col2"
    tbl.cell(1, 0).text = "Val1"
    tbl.cell(1, 1).text = "Val2"
    d.save(docx_path)

    extracted = extract_document(docx_path)
    assert "| Col1 | Col2 |" in extracted.full_text
    assert "| Val1 | Val2 |" in extracted.full_text


def test_nist_numbered_headings_detected_and_toc_ignored() -> None:
    text = (
        "2.2.2. Authenticator Requirements . . . 7\n"
        "2.2.3. Verifier Requirements 12\n\n"
        "2.2.2. Authenticator Requirements\n\n"
        "Authenticators must be bound to the subscriber.\n\n"
        "1. First list item.\n"
        "2. Second list item."
    )
    doc = _make_doc([text], file_type="pdf")
    tok = WhitespaceTokenizer()
    chunks = chunk_document(
        doc,
        config=ChunkingConfig(strategy="structure", chunk_size=100, overlap=10),
        encoder=tok,
    )

    headings = [c.section_heading for c in chunks]
    assert "2.2.2 Authenticator Requirements" in headings
    assert not any(h and ("7" in h or "12" in h) for h in headings)


def test_inspect_chunks_cli_and_pipeline_failure_marks_failed(
    tmp_path: Path, test_tenant: str, capsys: pytest.CaptureFixture[str]
) -> None:
    md_file = tmp_path / "sample.md"
    md_file.write_text("# Title\n\nSome sample content for inspection.", encoding="utf-8")

    # Test CLI inspect-chunks with Whitespace-sized doc? Use real CLI path.
    exit_code = cli_main(
        ["inspect-chunks", "--doc", str(md_file), "--strategy", "structure", "--limit", "2"]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "total_chunks=1" in captured.out
    assert "p.1" in captured.out

    # Test pipeline failure during chunking marks document status = 'failed'.
    class BrokenEncoder:
        model_name = "broken"

        def encode_with_offsets(self, text: str) -> list[tuple[int, int]]:
            raise RuntimeError("tokenizer boom")

        def count_tokens(self, text: str) -> int:
            raise RuntimeError("tokenizer boom")

    summary = ingest_directory(
        tenant_id=test_tenant,
        path=tmp_path,
        chunk_config=ChunkingConfig(strategy="structure", chunk_size=50, overlap=5),
        encoder=BrokenEncoder(),
    )
    assert summary.failed == 1
    assert "tokenizer boom" in (summary.results[0].error or "")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, error_message FROM documents WHERE tenant_id = %s",
                (test_tenant,),
            )
            row = cur.fetchone()
    assert row is not None
    assert row[0] == "failed"
    assert "tokenizer boom" in (row[1] or "")
