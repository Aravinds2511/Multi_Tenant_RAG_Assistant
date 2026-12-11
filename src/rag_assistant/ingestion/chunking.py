"""Text chunking strategies (fixed-overlap and structure-aware) with token & offset tracking."""

from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Any, Protocol

from rag_assistant.config import get_settings
from rag_assistant.ingestion.extractors import ExtractedDocument, PageText


class TokenEncoder(Protocol):
    """Protocol for tokenizers that map text to token character spans."""

    model_name: str

    def encode_with_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return (char_start, char_end) offsets for each token in text."""
        ...

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in text."""
        ...


class WhitespaceTokenizer:
    """Fast, offline regex tokenizer useful for unit tests."""

    def __init__(self, model_name: str = "whitespace") -> None:
        self.model_name = model_name

    def encode_with_offsets(self, text: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def count_tokens(self, text: str) -> int:
        return len(self.encode_with_offsets(text))


class HFTokenizer:
    """HuggingFace fast tokenizer wrapper matching the embedding model."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer

        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        # Prevent sequence-length warnings when tokenizing full documents before splitting.
        self._tokenizer.model_max_length = 10_000_000

    def encode_with_offsets(self, text: str) -> list[tuple[int, int]]:
        if not text:
            return []
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        return [(start, end) for start, end in encoded["offset_mapping"] if end > start]

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(
            self._tokenizer.encode(text, add_special_tokens=False, truncation=False)
        )


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str | None = None) -> HFTokenizer:
    """Return a cached HFTokenizer for the configured embedding model."""
    name = model_name or get_settings().embedding_model
    return HFTokenizer(name)


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration controlling chunking behavior and reproducibility."""

    strategy: str = "structure"
    chunk_size: int = 400
    overlap: int = 60
    tokenizer_model: str = "BAAI/bge-small-en-v1.5"
    version: str = "1.0"

    def __post_init__(self) -> None:
        if self.strategy not in {"fixed", "structure"}:
            raise ValueError(f"Unsupported chunking strategy: {self.strategy!r}")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.overlap < 0 or self.overlap >= self.chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")

    def to_metadata(self) -> dict[str, Any]:
        """Serialize configuration for reproducibility metadata."""
        return {
            "strategy": self.strategy,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "tokenizer_model": self.tokenizer_model,
            "version": self.version,
        }


@dataclass(frozen=True)
class Chunk:
    """A single document chunk with exact character offsets and page/section metadata."""

    chunk_index: int
    content: str
    token_count: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    char_start: int
    char_end: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_page_spans(pages: list[PageText]) -> list[tuple[int, int, int]]:
    """Map each non-empty PageText to its [start, end) character span in full_text."""
    spans: list[tuple[int, int, int]] = []
    cursor = 0
    for page in pages:
        if not page.text:
            continue
        start = cursor
        end = start + len(page.text)
        spans.append((page.page_number, start, end))
        cursor = end + 2  # "\n\n" separator used in extract_document
    return spans


def _resolve_page_range(
    char_start: int,
    char_end: int,
    page_spans: list[tuple[int, int, int]],
) -> tuple[int | None, int | None]:
    """Return (page_start, page_end) for a [char_start, char_end) slice."""
    matched = [
        page_num
        for page_num, p_start, p_end in page_spans
        if p_start < char_end and p_end > char_start
    ]
    if not matched:
        return None, None
    return min(matched), max(matched)


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading and trailing whitespace from [start, end), returning None if empty."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _split_span_fixed(
    full_text: str,
    span_start: int,
    span_end: int,
    config: ChunkingConfig,
    encoder: TokenEncoder,
) -> list[tuple[int, int, int]]:
    """Split [span_start, span_end) into (char_start, char_end, token_count) tuples."""
    trimmed = _trim_span(full_text, span_start, span_end)
    if trimmed is None:
        return []
    t_start, t_end = trimmed
    slice_text = full_text[t_start:t_end]
    token_offsets = encoder.encode_with_offsets(slice_text)
    if not token_offsets:
        return []

    if len(token_offsets) <= config.chunk_size:
        return [(t_start, t_end, len(token_offsets))]

    results: list[tuple[int, int, int]] = []
    n_tokens = len(token_offsets)
    tok_idx = 0

    while tok_idx < n_tokens:
        end_tok = min(tok_idx + config.chunk_size, n_tokens)
        raw_start = t_start + token_offsets[tok_idx][0]
        raw_end = t_start + token_offsets[end_tok - 1][1]

        # If splitting mid-word, try snapping back to the nearest whitespace boundary
        # within the trailing quarter of the window.
        if end_tok < n_tokens and raw_end < t_end and not full_text[raw_end].isspace():
            min_snap = raw_start + max(1, (raw_end - raw_start) * 3 // 4)
            snap = raw_end
            while snap > min_snap and not full_text[snap - 1].isspace():
                snap -= 1
            if snap > min_snap and full_text[snap - 1].isspace():
                snapped_end_tok = tok_idx
                while (
                    snapped_end_tok < end_tok
                    and t_start + token_offsets[snapped_end_tok][1] <= snap
                ):
                    snapped_end_tok += 1
                if snapped_end_tok > tok_idx:
                    end_tok = snapped_end_tok
                    raw_end = t_start + token_offsets[end_tok - 1][1]

        chunk_trim = _trim_span(full_text, raw_start, raw_end)
        if chunk_trim is not None:
            c_start, c_end = chunk_trim
            tok_count = end_tok - tok_idx
            results.append((c_start, c_end, tok_count))

        if end_tok >= n_tokens:
            break

        next_tok = end_tok - config.overlap
        if next_tok <= tok_idx:
            next_tok = tok_idx + 1
        tok_idx = next_tok

    return results


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){1,3})\.?\s+([A-Z][^\n]{2,80})$")
_TOC_LINE_RE = re.compile(r"(?:\.\s*){3,}|\s+\d+$")


def _parse_heading(line: str) -> tuple[int, str] | None:
    """Detect Markdown or numbered subsection headings, returning (level, title)."""
    md_match = _MD_HEADING_RE.match(line)
    if md_match:
        return len(md_match.group(1)), md_match.group(2).strip()

    num_match = _NUM_HEADING_RE.match(line)
    if num_match:
        title = num_match.group(2).strip()
        if not title.endswith((".", ",", ";")) and not _TOC_LINE_RE.search(title):
            level = num_match.group(1).count(".") + 1
            return min(level, 6), f"{num_match.group(1)} {title}"

    return None


def _is_table_line(line: str) -> bool:
    """Return True if a line looks like a Markdown or multi-pipe table row."""
    stripped = line.strip()
    return stripped.startswith("|") or stripped.count("|") >= 2


@dataclass
class _Block:
    """Logical block (paragraph, table, or list) inside a section."""

    start: int
    end: int
    section_heading: str | None
    is_heading_only: bool = False


def _segment_into_blocks(full_text: str) -> list[_Block]:
    """Split full_text into structure-aware blocks with heading breadcrumbs."""
    blocks: list[_Block] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading: str | None = None

    lines_with_offsets: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in full_text.splitlines(keepends=True):
        line_no_nl = raw_line.rstrip("\r\n")
        lines_with_offsets.append((pos, pos + len(line_no_nl), line_no_nl))
        pos += len(raw_line)

    block_start: int | None = None
    block_end: int | None = None
    in_table = False
    block_is_heading_only = False

    def flush_block() -> None:
        nonlocal block_start, block_end, in_table, block_is_heading_only
        if block_start is not None and block_end is not None:
            trimmed = _trim_span(full_text, block_start, block_end)
            if trimmed is not None:
                blocks.append(
                    _Block(
                        trimmed[0],
                        trimmed[1],
                        current_heading,
                        is_heading_only=block_is_heading_only,
                    )
                )
        block_start = None
        block_end = None
        in_table = False
        block_is_heading_only = False

    for line_start, line_end, line in lines_with_offsets:
        stripped = line.strip()
        if not stripped:
            flush_block()
            continue

        heading = _parse_heading(stripped)
        if heading is not None:
            flush_block()
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading = " > ".join(t for _, t in heading_stack)
            # Keep the heading line attached to the start of the new section block.
            block_start = line_start
            block_end = line_end
            in_table = False
            block_is_heading_only = True
            continue

        line_is_table = _is_table_line(stripped)
        if block_start is None:
            block_start = line_start
            block_end = line_end
            in_table = line_is_table
            block_is_heading_only = False
        elif line_is_table != in_table and not block_is_heading_only:
            flush_block()
            block_start = line_start
            block_end = line_end
            in_table = line_is_table
            block_is_heading_only = False
        else:
            block_end = line_end
            in_table = in_table or line_is_table
            block_is_heading_only = False

    flush_block()
    return blocks


def chunk_document(
    document: ExtractedDocument,
    config: ChunkingConfig | None = None,
    encoder: TokenEncoder | None = None,
) -> list[Chunk]:
    """Chunk an ExtractedDocument according to the configured strategy."""
    cfg = config or ChunkingConfig(
        strategy=get_settings().chunk_strategy,
        chunk_size=get_settings().chunk_size,
        overlap=get_settings().chunk_overlap,
        tokenizer_model=get_settings().embedding_model,
        version=get_settings().chunking_version,
    )
    tok = encoder or get_tokenizer(cfg.tokenizer_model)
    full_text = document.full_text
    if not full_text or not full_text.strip():
        return []

    page_spans = _compute_page_spans(document.pages)
    chunks: list[Chunk] = []

    if cfg.strategy == "fixed":
        spans = _split_span_fixed(full_text, 0, len(full_text), cfg, tok)
        for idx, (c_start, c_end, tok_count) in enumerate(spans):
            p_start, p_end = _resolve_page_range(c_start, c_end, page_spans)
            chunks.append(
                Chunk(
                    chunk_index=idx,
                    content=full_text[c_start:c_end],
                    token_count=tok_count,
                    page_start=p_start,
                    page_end=p_end,
                    section_heading=None,
                    char_start=c_start,
                    char_end=c_end,
                    metadata={"strategy": cfg.strategy},
                )
            )
        return chunks

    # Strategy B: structure-aware
    blocks = _segment_into_blocks(full_text)
    pending_start: int | None = None
    pending_end: int | None = None
    pending_heading: str | None = None
    pending_heading_only = False

    def emit_span(s_start: int, s_end: int, heading: str | None) -> None:
        trimmed = _trim_span(full_text, s_start, s_end)
        if trimmed is None:
            return
        c_start, c_end = trimmed
        tok_count = tok.count_tokens(full_text[c_start:c_end])
        if tok_count == 0:
            return
        p_start, p_end = _resolve_page_range(c_start, c_end, page_spans)
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                content=full_text[c_start:c_end],
                token_count=tok_count,
                page_start=p_start,
                page_end=p_end,
                section_heading=heading,
                char_start=c_start,
                char_end=c_end,
                metadata={"strategy": cfg.strategy},
            )
        )

    def flush_pending() -> None:
        nonlocal pending_start, pending_end, pending_heading, pending_heading_only
        if pending_start is not None and pending_end is not None:
            emit_span(pending_start, pending_end, pending_heading)
        pending_start = None
        pending_end = None
        pending_heading = None
        pending_heading_only = False

    for block in blocks:
        block_tokens = tok.count_tokens(full_text[block.start : block.end])

        # Heading changed: merge heading-only pending spans into the next block when possible
        # so parent headings don't become tiny orphan chunks.
        if pending_start is not None and block.section_heading != pending_heading:
            if (
                pending_heading_only
                and block_tokens <= cfg.chunk_size
                and tok.count_tokens(full_text[pending_start : block.end]) <= cfg.chunk_size
            ):
                pending_end = block.end
                pending_heading = block.section_heading
                pending_heading_only = block.is_heading_only
                continue
            if not (pending_heading_only and block_tokens > cfg.chunk_size):
                flush_pending()

        if block_tokens > cfg.chunk_size:
            if pending_start is not None and pending_heading_only:
                split_start = pending_start
                pending_start = None
                pending_end = None
                pending_heading = None
                pending_heading_only = False
            else:
                flush_pending()
                split_start = block.start
            sub_spans = _split_span_fixed(
                full_text, split_start, block.end, cfg, tok
            )
            for c_start, c_end, tok_count in sub_spans:
                p_start, p_end = _resolve_page_range(c_start, c_end, page_spans)
                chunks.append(
                    Chunk(
                        chunk_index=len(chunks),
                        content=full_text[c_start:c_end],
                        token_count=tok_count,
                        page_start=p_start,
                        page_end=p_end,
                        section_heading=block.section_heading,
                        char_start=c_start,
                        char_end=c_end,
                        metadata={"strategy": cfg.strategy},
                    )
                )
            continue

        if pending_start is None:
            pending_start = block.start
            pending_end = block.end
            pending_heading = block.section_heading
            pending_heading_only = block.is_heading_only
        else:
            candidate_tokens = tok.count_tokens(full_text[pending_start : block.end])
            if candidate_tokens <= cfg.chunk_size:
                pending_end = block.end
                pending_heading_only = pending_heading_only and block.is_heading_only
            else:
                flush_pending()
                pending_start = block.start
                pending_end = block.end
                pending_heading = block.section_heading
                pending_heading_only = block.is_heading_only

    flush_pending()
    return chunks
