"""Optional LLM-based query rewriter for retrieval."""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_assistant.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

REWRITE_SYSTEM_PROMPT = """You are a search query rewriter for a technical security and engineering knowledge base.

Rewrite the user's question into a concise, standalone search query optimized for both keyword and semantic retrieval.

Rules:
1. Expand common abbreviations or acronyms when helpful, while KEEPING the original exact identifiers, standard numbers, and technical terms (for example: "NIST SP 800-63B", "MITRE ATT&CK T1110", "Argon2id", "ABAC").
2. Do NOT answer the question.
3. Do NOT add unrelated topics or speculative constraints.
4. Output ONLY the rewritten search query on a single line, with no quotes or preamble."""


def rewrite_query(
    query: str,
    llm_client: "LLMClient | None" = None,
) -> str:
    """Rewrite a user query for retrieval, falling back to the original query on failure."""
    stripped = query.strip()
    if not stripped:
        return query

    from rag_assistant.generation.llm_client import LLMError, get_llm_client

    client = llm_client or get_llm_client()
    try:
        rewritten = client.generate(REWRITE_SYSTEM_PROMPT, stripped)
    except LLMError as exc:
        logger.warning("Query rewriting failed (%s); falling back to original query.", exc)
        return query

    first_line = next((line.strip() for line in rewritten.splitlines() if line.strip()), "")
    cleaned = " ".join(first_line.strip("\"'").split())
    if not cleaned:
        return query
    return cleaned
