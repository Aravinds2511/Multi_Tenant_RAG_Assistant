"""Document extractors (PDF, DOCX, TXT/MD) and text normalization."""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any

import docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MIN_PAGE_TEXT_CHARS = 20


class ExtractionError(Exception):
    """Raised when document extraction fails."""


class UnsupportedFileTypeError(ExtractionError):
    """Raised when a file has an unsupported extension."""


class EmptyFileError(ExtractionError):
    """Raised when a file is 0 bytes or contains no extractable text."""


@dataclass(frozen=True)
class PageText:
    """Extracted and normalized text for a single page or logical section."""

    page_number: int
    text: str
    is_empty_or_scanned: bool = False


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized extraction result for a document."""

    file_type: str
    pages: list[PageText]
    full_text: str
    metadata: dict[str, Any]


def normalize_text(text: str) -> str:
    """Clean null bytes, broken hyphenation, and excessive whitespace."""
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words split across a line break with a trailing hyphen.
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)
    # Collapse runs of spaces/tabs on each line without destroying paragraph breaks.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf(path: Path) -> list[PageText]:
    """Extract normalized page texts from a PDF file using PyMuPDF."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise ExtractionError(f"Failed to open PDF '{path.name}': {exc}") from exc

    try:
        if len(doc) == 0:
            raise EmptyFileError(f"PDF '{path.name}' has 0 pages.")

        pages: list[PageText] = []
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            normalized = normalize_text(raw_text)
            is_empty = len(normalized) < MIN_PAGE_TEXT_CHARS
            pages.append(
                PageText(
                    page_number=idx,
                    text=normalized,
                    is_empty_or_scanned=is_empty,
                )
            )
    finally:
        doc.close()

    if not any(p.text for p in pages):
        raise EmptyFileError(
            f"PDF '{path.name}' contains no extractable text (possibly scanned or empty)."
        )

    return pages


def extract_docx(path: Path) -> list[PageText]:
    """Extract normalized text from paragraphs and tables of a DOCX file in document order."""
    try:
        document = docx.Document(path)
    except Exception as exc:
        raise ExtractionError(f"Failed to open DOCX '{path.name}': {exc}") from exc

    parts: list[str] = []
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            text = para.text.strip()
            if text:
                style_name = (para.style.name or "") if para.style else ""
                heading_match = re.match(r"^Heading\s+([1-6])$", style_name, re.IGNORECASE)
                if heading_match and not text.startswith("#"):
                    level = int(heading_match.group(1))
                    text = f"{'#' * level} {text}"
                elif style_name.lower() == "title" and not text.startswith("#"):
                    text = f"# {text}"
                parts.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            for row in table.rows:
                seen_tcs: set[int] = set()
                cells: list[str] = []
                for cell in row.cells:
                    tc_id = id(cell._tc)
                    if tc_id in seen_tcs:
                        continue
                    seen_tcs.add(tc_id)
                    cell_text = cell.text.strip()
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    parts.append(f"| {' | '.join(cells)} |")

    normalized = normalize_text("\n\n".join(parts))
    if not normalized:
        raise EmptyFileError(f"DOCX '{path.name}' contains no extractable text.")

    return [PageText(page_number=1, text=normalized, is_empty_or_scanned=False)]


def extract_txt(path: Path) -> list[PageText]:
    """Extract normalized text from a UTF-8 or fallback-encoded TXT/MD file."""
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw_bytes.decode("latin-1")

    normalized = normalize_text(text)
    if not normalized:
        raise EmptyFileError(f"Text file '{path.name}' contains no extractable text.")

    return [PageText(page_number=1, text=normalized, is_empty_or_scanned=False)]


def extract_document(path: Path) -> ExtractedDocument:
    """Validate and extract normalized text from a supported document path."""
    if not path.is_file():
        raise ExtractionError(f"Path is not a file: '{path}'")

    if path.stat().st_size == 0:
        raise EmptyFileError(f"File '{path.name}' is empty (0 bytes).")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or '<none>'}' for '{path.name}'."
        )

    if ext == ".pdf":
        pages = extract_pdf(path)
    elif ext == ".docx":
        pages = extract_docx(path)
    else:
        pages = extract_txt(path)

    full_text = "\n\n".join(p.text for p in pages if p.text)
    scanned_pages = [p.page_number for p in pages if p.is_empty_or_scanned]
    if scanned_pages:
        logger.warning(
            "Document '%s' has %d empty/possibly scanned page(s): %s",
            path.name,
            len(scanned_pages),
            scanned_pages,
        )
    metadata: dict[str, Any] = {
        "page_count": len(pages),
        "char_count": len(full_text),
        "empty_or_scanned_pages": scanned_pages,
    }

    return ExtractedDocument(
        file_type=ext.lstrip("."),
        pages=pages,
        full_text=full_text,
        metadata=metadata,
    )
