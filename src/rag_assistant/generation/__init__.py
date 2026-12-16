"""Grounded answer generation, prompts, and LLM client adapters."""

from rag_assistant.generation.llm_client import (
    GeminiClient,
    LLMClient,
    LLMError,
    OllamaClient,
    OpenAIClient,
    get_llm_client,
)
from rag_assistant.generation.prompts import (
    ABSTENTION_ANSWER,
    SYSTEM_PROMPT,
    build_user_prompt,
    format_evidence_context,
)
from rag_assistant.generation.qa import (
    Citation,
    QAResponse,
    answer_question,
    generate_grounded_answer,
)

__all__ = [
    "ABSTENTION_ANSWER",
    "Citation",
    "GeminiClient",
    "LLMClient",
    "LLMError",
    "OllamaClient",
    "OpenAIClient",
    "QAResponse",
    "SYSTEM_PROMPT",
    "answer_question",
    "build_user_prompt",
    "format_evidence_context",
    "generate_grounded_answer",
    "get_llm_client",
]
