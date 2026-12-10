"""Document extractors (PDF, DOCX, TXT/MD) and text normalization."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import docx
import pymupdf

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
    """Extract normalized text from paragraphs and tables of a DOCX file."""
    try:
        document = docx.Document(path)
    except Exception as exc:
        raise ExtractionError(f"Failed to open DOCX '{path.name}': {exc}") from exc

    parts: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    normalized = normalize_text("\n\n".join(parts))
    if not normalized:
        raise EmptyFileError(f"DOCX '{path.name}' contains no extractable text.")

    return [PageText(page_number=1, text=normalized, is_empty_or_scanned=False)]


def extract_txt(path: Path) -> list[PageText]:
    """Extract normalized text from a UTF-8 or fallback-encoded TXT/MD file."""
    raw_bytes = path.read_bytes()
    text: str | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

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
