"""Langfuse Cloud tracing wrapper with graceful no-op fallback and privacy controls."""

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import logging
import sys
import threading
from typing import Any

from rag_assistant.config import get_settings
from rag_assistant.observability.logging import request_id_var

logger = logging.getLogger("rag_assistant.tracing")

_client_lock = threading.Lock()
_cached_client: Any | None = None
_cached_signature: tuple[bool, str | None, str | None, str] | None = None


def _redact_or_keep(text: str | None, capture_content: bool) -> str | None:
    if text is None:
        return None
    if capture_content:
        return text
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"[redacted len={len(text)} sha256={digest}]"


def _get_langfuse_client() -> tuple[Any | None, bool]:
    """Return (langfuse_client_or_none, capture_content)."""
    settings = get_settings()
    sig = (
        settings.langfuse_enabled,
        settings.langfuse_public_key,
        settings.langfuse_secret_key,
        settings.langfuse_host,
    )
    if not (settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key):
        return None, settings.observability_capture_content

    global _cached_client, _cached_signature
    with _client_lock:
        if _cached_signature == sig and _cached_client is not None:
            return _cached_client, settings.observability_capture_content
        try:
            from langfuse import Langfuse

            _cached_client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            _cached_signature = sig
        except Exception as exc:
            logger.warning("langfuse_init_failed", extra={"error": str(exc)})
            _cached_client = None
            _cached_signature = sig
    return _cached_client, settings.observability_capture_content


def sanitize_trace_payload(
    *,
    question: str | None,
    answer: str | None = None,
    capture_content: bool | None = None,
) -> dict[str, Any]:
    """Prepare Langfuse input/output payloads honoring OBSERVABILITY_CAPTURE_CONTENT."""
    capture = get_settings().observability_capture_content if capture_content is None else capture_content
    return {
        "input": {"question": _redact_or_keep(question, capture)},
        "output": {"answer": _redact_or_keep(answer, capture)} if answer is not None else None,
    }


def update_observation(
    obs: Any | None,
    *,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
    usage_details: dict[str, int] | None = None,
) -> None:
    """Safely attach output, model, usage_details, or metadata to an active Langfuse observation."""
    if obs is None or not hasattr(obs, "update"):
        return
    kwargs: dict[str, Any] = {}
    if output is not None:
        kwargs["output"] = output
    if metadata is not None:
        kwargs["metadata"] = metadata
    if model is not None:
        kwargs["model"] = model
    if usage_details:
        kwargs["usage_details"] = usage_details
    if not kwargs:
        return
    try:
        obs.update(**kwargs)
    except Exception as exc:
        logger.warning("langfuse_update_failed", extra={"error": str(exc)})


@contextmanager
def _safe_observation(
    name: str,
    *,
    as_type: str = "span",
    trace_context: dict[str, Any] | None = None,
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
) -> Iterator[Any | None]:
    """Enter a Langfuse observation without ever swallowing caller exceptions."""
    client, _ = _get_langfuse_client()
    cm: Any | None = None
    obs: Any | None = None

    if client is not None and hasattr(client, "start_as_current_observation"):
        kwargs: dict[str, Any] = {
            "as_type": as_type,
            "name": name,
            "metadata": metadata or {},
        }
        if trace_context is not None:
            kwargs["trace_context"] = trace_context
        if input_data is not None:
            kwargs["input"] = input_data
        if model is not None:
            kwargs["model"] = model
        try:
            cm = client.start_as_current_observation(**kwargs)
            obs = cm.__enter__()
        except Exception as exc:
            logger.warning("langfuse_span_failed", extra={"span": name, "error": str(exc)})
            cm = None
            obs = None

    exc_info: tuple[Any, Any, Any] = (None, None, None)
    try:
        yield obs
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        if cm is not None:
            try:
                cm.__exit__(*exc_info)
            except Exception as exc:
                logger.warning("langfuse_span_exit_failed", extra={"span": name, "error": str(exc)})


@contextmanager
def rag_trace(
    *,
    trace_id: str,
    tenant_id: str,
    user_id: int | None,
    retrieval_mode: str,
    question: str,
) -> Iterator[Any | None]:
    """Open the parent Langfuse observation for a /ask request so child spans nest cleanly."""
    _, capture = _get_langfuse_client()
    payload = sanitize_trace_payload(question=question, answer=None, capture_content=capture)
    otel_trace_id = trace_id.replace("-", "")
    metadata: dict[str, Any] = {
        "trace_id": trace_id,
        "request_id": request_id_var.get(),
        "tenant_id": tenant_id,
        "user_id": user_id,
        "retrieval_mode": retrieval_mode,
        "capture_content": capture,
    }
    with _safe_observation(
        "rag_ask",
        as_type="span",
        trace_context={"trace_id": otel_trace_id},
        input_data=payload["input"],
        metadata=metadata,
    ) as obs:
        yield obs


@contextmanager
def ingestion_trace(
    *,
    job_id: str,
    force: bool = False,
    tenant_id: str | None = None,
    document_id: int | None = None,
    attempt: int | None = None,
) -> Iterator[Any | None]:
    """Open a parent Langfuse observation for an async document ingestion job."""
    _, capture = _get_langfuse_client()
    raw_id = job_id.replace("-", "").lower()
    is_hex_32 = len(raw_id) == 32 and all(c in "0123456789abcdef" for c in raw_id)
    metadata: dict[str, Any] = {
        "job_id": job_id,
        "force": force,
        "capture_content": capture,
    }
    if tenant_id is not None:
        metadata["tenant_id"] = tenant_id
    if document_id is not None:
        metadata["document_id"] = document_id
    if attempt is not None:
        metadata["attempt"] = attempt
    with _safe_observation(
        "ingestion",
        as_type="span",
        trace_context={"trace_id": raw_id} if is_hex_32 else None,
        metadata=metadata,
    ) as obs:
        yield obs


@contextmanager
def trace_span(
    name: str,
    metadata: dict[str, Any] | None = None,
    *,
    as_type: str = "span",
    model: str | None = None,
) -> Iterator[Any | None]:
    """Context manager wrapping a child span/generation in Langfuse when active (no-op otherwise)."""
    with _safe_observation(
        name,
        as_type=as_type,
        metadata=metadata,
        model=model,
    ) as obs:
        yield obs


def record_rag_trace(
    *,
    trace_id: str,
    tenant_id: str,
    user_id: int | None,
    retrieval_mode: str,
    question: str,
    answer: str | None,
    abstained: bool,
    abstention_reason: str | None,
    top_vector_score: float | None,
    retrieved_chunk_ids: list[int],
    invalid_citation_ids: list[int],
    latencies_ms: dict[str, float],
    llm_provider: str | None = None,
    llm_model: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    error_message: str | None = None,
) -> None:
    """Emit a standalone completed RAG trace to Langfuse Cloud if enabled, or no-op safely."""
    _, capture = _get_langfuse_client()
    payload = sanitize_trace_payload(question=question, answer=answer, capture_content=capture)
    metadata: dict[str, Any] = {
        "trace_id": trace_id,
        "request_id": request_id_var.get(),
        "tenant_id": tenant_id,
        "user_id": user_id,
        "retrieval_mode": retrieval_mode,
        "abstained": abstained,
        "abstention_reason": abstention_reason,
        "top_vector_score": top_vector_score,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "invalid_citation_ids": invalid_citation_ids,
        "latencies_ms": latencies_ms,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "error_message": error_message,
        "capture_content": capture,
    }
    with _safe_observation(
        "rag_ask",
        as_type="span",
        trace_context={"trace_id": trace_id.replace("-", "")},
        input_data=payload["input"],
        metadata=metadata,
    ) as obs:
        update_observation(obs, output=payload["output"])


def flush_tracing() -> None:
    """Flush buffered Langfuse events cleanly during shutdown."""
    global _cached_client
    with _client_lock:
        client = _cached_client
    if client is None:
        return
    try:
        if hasattr(client, "flush"):
            client.flush()
    except Exception as exc:
        logger.warning("langfuse_flush_failed", extra={"error": str(exc)})
