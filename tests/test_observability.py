"""Tests for Step 1.5 LLM metadata, Langfuse no-op/privacy, query_traces, and admin metrics."""

from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import pytest

from rag_assistant.api.app import create_app
from rag_assistant.api.auth import create_user
from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.generation import llm_client as llm_mod
from rag_assistant.generation.llm_client import (
    GeminiClient,
    LLMError,
    LLMResult,
    OllamaClient,
    OpenAIClient,
    call_llm_with_metadata,
)
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.observability.tracing import (
    flush_tracing,
    record_rag_trace,
    sanitize_trace_payload,
    trace_span,
)

_TEST_SECRET = "test-obs-jwt-secret-key-at-least-32-bytes-long!"
_PASSWORD = "correct-horse-battery-staple"


class _FakeRedis:
    def ping(self) -> bool:
        return True


class _MetadataLLM:
    def __init__(self, result: LLMResult | Exception) -> None:
        self.result = result

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_with_metadata(system_prompt, user_prompt).text

    def generate_with_metadata(self, system_prompt: str, user_prompt: str) -> LLMResult:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _LegacyLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "legacy answer"


def _login(client: TestClient, email: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": _PASSWORD})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    apply_migrations()
    monkeypatch.setenv("JWT_SECRET_KEY", _TEST_SECRET)
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def tenants() -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"test_obs_a_{suffix}"
    tenant_b = f"test_obs_b_{suffix}"
    yield tenant_a, tenant_b
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM query_traces WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
            cur.execute(
                "DELETE FROM documents WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
            cur.execute(
                "DELETE FROM users WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
        conn.commit()


def test_llm_token_metadata_extraction_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ollama
    monkeypatch.setattr(
        llm_mod,
        "_post_json",
        lambda url, payload, headers=None, timeout_seconds=60.0: {
            "message": {"content": "ollama ok"},
            "prompt_eval_count": 120,
            "eval_count": 30,
        },
    )
    ollama_res = OllamaClient(model="llama3.1:8b").generate_with_metadata("sys", "user")
    assert ollama_res.text == "ollama ok"
    assert ollama_res.prompt_tokens == 120
    assert ollama_res.completion_tokens == 30
    assert ollama_res.total_tokens == 150
    assert ollama_res.provider == "ollama"
    assert ollama_res.latency_ms is not None

    # OpenAI / OpenRouter
    monkeypatch.setattr(
        llm_mod,
        "_post_json",
        lambda url, payload, headers=None, timeout_seconds=60.0: {
            "choices": [{"message": {"content": "openai ok"}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
        },
    )
    openai_res = OpenAIClient(
        model="gpt-4o-mini",
        api_key="k",
        provider_name="openrouter",
    ).generate_with_metadata("sys", "user")
    assert openai_res.text == "openai ok"
    assert openai_res.total_tokens == 100
    assert openai_res.provider == "openrouter"

    # Gemini
    monkeypatch.setattr(
        llm_mod,
        "_post_json",
        lambda url, payload, headers=None, timeout_seconds=60.0: {
            "candidates": [{"content": {"parts": [{"text": "gemini ok"}]}}],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 15,
                "totalTokenCount": 65,
            },
        },
    )
    gemini_res = GeminiClient(model="gemini-2.0-flash", api_key="k").generate_with_metadata(
        "sys", "user"
    )
    assert gemini_res.text == "gemini ok"
    assert gemini_res.total_tokens == 65
    assert gemini_res.provider == "gemini"

    # Legacy .generate()-only fallback
    legacy_res = call_llm_with_metadata(_LegacyLLM(), "sys", "user")
    assert legacy_res.text == "legacy answer"
    assert legacy_res.prompt_tokens is None
    assert legacy_res.latency_ms is not None


def test_langfuse_noop_and_privacy_redaction(env: None) -> None:
    redacted = sanitize_trace_payload(
        question="What is the secret salary band?",
        answer="Confidential answer.",
        capture_content=False,
    )
    assert "salary" not in redacted["input"]["question"]
    assert "Confidential" not in redacted["output"]["answer"]
    assert redacted["input"]["question"].startswith("[redacted len=")

    captured = sanitize_trace_payload(
        question="Public FAQ",
        answer="Public answer",
        capture_content=True,
    )
    assert captured["input"]["question"] == "Public FAQ"
    assert captured["output"]["answer"] == "Public answer"

    # Calling trace helpers with Langfuse disabled must be a silent no-op.
    with trace_span("retrieval", {"mode": "hybrid"}):
        pass
    record_rag_trace(
        trace_id=str(uuid.uuid4()),
        tenant_id="noop_tenant",
        user_id=None,
        retrieval_mode="hybrid",
        question="test",
        answer="test",
        abstained=False,
        abstention_reason=None,
        top_vector_score=0.9,
        retrieved_chunk_ids=[],
        invalid_citation_ids=[],
        latencies_ms={"total_ms": 10.0},
    )
    flush_tracing()


def test_query_traces_admin_metrics_rbac_and_tenant_isolation(
    tmp_path: Path,
    env: None,
    tenants: tuple[str, str],
) -> None:
    tenant_a, tenant_b = tenants
    suffix = uuid.uuid4().hex[:6]
    admin_a_email = f"admin_a_{suffix}@example.com"
    member_a_email = f"member_a_{suffix}@example.com"
    admin_b_email = f"admin_b_{suffix}@example.com"

    create_user(
        email=admin_a_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=True,
    )
    create_user(
        email=member_a_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=False,
    )
    create_user(
        email=admin_b_email,
        password=_PASSWORD,
        tenant_id=tenant_b,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=True,
    )

    doc_dir = tmp_path / "alpha"
    doc_dir.mkdir()
    (doc_dir / "ssh.txt").write_text(
        "SSH Policy\n\nAll SSH logins require hardware FIDO2 security keys.",
        encoding="utf-8",
    )
    assert ingest_directory(tenant_a, doc_dir).done == 1

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant_a,))
        cid = int(cur.fetchone()[0])

    # 1. Answered query with valid + invalid citation and token usage.
    answered_llm = _MetadataLLM(
        LLMResult(
            text=f"Use FIDO2 keys [chunk:{cid}] [chunk:999999].",
            prompt_tokens=100,
            completion_tokens=25,
            total_tokens=125,
            latency_ms=42.5,
            provider="ollama",
            model="llama3.1:8b",
        )
    )
    with TestClient(create_app(llm_client=answered_llm, redis_client=_FakeRedis())) as client:
        admin_a = _login(client, admin_a_email)
        member_a = _login(client, member_a_email)
        admin_b = _login(client, admin_b_email)

        # Non-admin gets 403 on all admin routes.
        for path in ("/api/v1/admin/metrics", "/api/v1/admin/guardrails", "/api/v1/admin/traces"):
            assert client.get(path, headers=member_a).status_code == 403

        r1 = client.post(
            "/api/v1/ask",
            json={"question": "What do SSH logins require?", "abstention_threshold": 0.4},
            headers=admin_a,
        )
        assert r1.status_code == 200
        assert r1.json()["abstained"] is False

        # 2. Low-score abstention.
        r2 = client.post(
            "/api/v1/ask",
            json={"question": "What is on the lunch menu today?", "abstention_threshold": 0.65},
            headers=admin_a,
        )
        assert r2.status_code == 200
        assert r2.json()["abstained"] is True

    # 3. LLM error trace (502).
    failing_llm = _MetadataLLM(LLMError("upstream 503"))
    with TestClient(create_app(llm_client=failing_llm, redis_client=_FakeRedis())) as client:
        admin_a = _login(client, admin_a_email)
        admin_b = _login(client, admin_b_email)

        r3 = client.post(
            "/api/v1/ask",
            json={"question": "What do SSH logins require?", "abstention_threshold": 0.4},
            headers=admin_a,
        )
        assert r3.status_code == 502

        metrics_a = client.get("/api/v1/admin/metrics?window_hours=24", headers=admin_a)
        assert metrics_a.status_code == 200
        data_a = metrics_a.json()
        assert data_a["total_queries"] == 3
        assert data_a["abstained_count"] == 1
        assert data_a["abstention_breakdown"].get("low_score") == 1
        assert data_a["error_count"] == 1
        assert data_a["prompt_tokens"] == 100
        assert data_a["completion_tokens"] == 25
        assert data_a["total_tokens"] == 125
        assert data_a["invalid_citation_count"] == 1
        assert data_a["p50_latency_ms"] is not None
        assert data_a["p95_latency_ms"] is not None

        traces_a = client.get("/api/v1/admin/traces?limit=10", headers=admin_a)
        assert traces_a.status_code == 200
        assert len(traces_a.json()) == 3
        assert all(t["request_id"] for t in traces_a.json())

        guardrails_a = client.get("/api/v1/admin/guardrails?window_hours=24", headers=admin_a)
        assert guardrails_a.status_code == 200
        assert guardrails_a.json()["by_action"]["none"] == 3

        # Tenant B admin sees 0 traces/queries.
        metrics_b = client.get("/api/v1/admin/metrics?window_hours=24", headers=admin_b).json()
        assert metrics_b["total_queries"] == 0
        assert client.get("/api/v1/admin/traces?limit=10", headers=admin_b).json() == []


def test_langfuse_enabled_nested_spans_usage_and_exception_propagation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tenants: tuple[str, str],
) -> None:
    from rag_assistant.observability import tracing as tracing_mod

    tenant_a, _ = tenants
    suffix = uuid.uuid4().hex[:6]
    email = f"lf_{suffix}@example.com"
    create_user(
        email=email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=True,
    )
    doc_dir = tmp_path / "lf_docs"
    doc_dir.mkdir()
    (doc_dir / "tls.txt").write_text(
        "TLS Policy\n\nAll external APIs must enforce TLS 1.3.",
        encoding="utf-8",
    )
    assert ingest_directory(tenant_a, doc_dir).done == 1
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant_a,))
        cid = int(cur.fetchone()[0])

    stack: list[dict[str, object]] = []
    recorded: list[dict[str, object]] = []

    class _FakeObs:
        def __init__(self, record: dict[str, object]) -> None:
            self.record = record

        def update(self, **kwargs: object) -> None:
            self.record.update(kwargs)

    class _FakeCM:
        def __init__(self, record: dict[str, object]) -> None:
            self.record = record

        def __enter__(self) -> _FakeObs:
            self.record["parent"] = stack[-1]["name"] if stack else None
            stack.append(self.record)
            recorded.append(self.record)
            return _FakeObs(self.record)

        def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
            stack.pop()
            self.record["exc_type"] = exc_type
            return False

    class _FakeLangfuse:
        def start_as_current_observation(self, **kwargs: object) -> _FakeCM:
            return _FakeCM(dict(kwargs))

        def flush(self) -> None:
            return None

    monkeypatch.setenv("JWT_SECRET_KEY", _TEST_SECRET)
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("OBSERVABILITY_CAPTURE_CONTENT", "false")
    get_settings.cache_clear()
    monkeypatch.setattr(tracing_mod, "_get_langfuse_client", lambda: (_FakeLangfuse(), False))

    try:
        # 1. Exceptions inside trace_span propagate cleanly (no RuntimeError double-yield).
        with pytest.raises(LLMError, match="boom"):
            with trace_span("llm_generation", as_type="generation"):
                raise LLMError("boom")
        assert recorded[-1]["exc_type"] is LLMError

        recorded.clear()

        # 2. Full /ask nests child spans under rag_ask, captures generation usage, and redacts content.
        llm = _MetadataLLM(
            LLMResult(
                text=f"External APIs enforce TLS 1.3 [chunk:{cid}].",
                prompt_tokens=40,
                completion_tokens=10,
                total_tokens=50,
                latency_ms=12.0,
                provider="gemini",
                model="gemini-2.0-flash",
            )
        )
        with TestClient(create_app(llm_client=llm, redis_client=_FakeRedis())) as client:
            headers = _login(client, email)
            resp = client.post(
                "/api/v1/ask",
                json={"question": "Secret TLS question?", "abstention_threshold": 0.4},
                headers=headers,
            )
            assert resp.status_code == 200
            trace_row = client.get("/api/v1/admin/traces?limit=1", headers=headers).json()[0]

        by_name = {r["name"]: r for r in recorded}
        assert "rag_ask" in by_name
        root = by_name["rag_ask"]
        assert root["parent"] is None
        assert root["trace_context"]["trace_id"] == trace_row["id"].replace("-", "")
        assert "Secret TLS" not in str(root["input"])
        assert "TLS 1.3" not in str(root["output"])

        assert by_name["retrieval"]["parent"] == "rag_ask"
        assert by_name["vector_search"]["parent"] == "retrieval"
        assert by_name["fts_search"]["parent"] == "retrieval"

        gen = by_name["llm_generation"]
        assert gen["parent"] == "rag_ask"
        assert gen["as_type"] == "generation"
        assert gen["model"] == "gemini-2.0-flash"
        assert gen["usage_details"] == {"input": 40, "output": 10, "total": 50}
    finally:
        get_settings.cache_clear()


def test_ingestion_trace_emits_span_with_job_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_assistant.observability import tracing as tracing_mod
    from rag_assistant.observability.tracing import ingestion_trace, update_observation

    recorded: list[dict[str, object]] = []

    class _FakeObs:
        def __init__(self, record: dict[str, object]) -> None:
            self.record = record

        def update(self, **kwargs: object) -> None:
            self.record.update(kwargs)

    class _FakeCM:
        def __init__(self, record: dict[str, object]) -> None:
            self.record = record

        def __enter__(self) -> _FakeObs:
            recorded.append(self.record)
            return _FakeObs(self.record)

        def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
            return False

    class _FakeLangfuse:
        def start_as_current_observation(self, **kwargs: object) -> _FakeCM:
            return _FakeCM(dict(kwargs))

    monkeypatch.setattr(tracing_mod, "_get_langfuse_client", lambda: (_FakeLangfuse(), False))
    job_id = str(uuid.uuid4())
    with ingestion_trace(job_id=job_id, force=True, tenant_id="alpha", document_id=7, attempt=1) as obs:
        update_observation(obs, metadata={"job_id": job_id, "status": "done", "chunk_count": 12})

    assert len(recorded) == 1
    span = recorded[0]
    assert span["name"] == "ingestion"
    assert span["as_type"] == "span"
    assert span["trace_context"] == {"trace_id": job_id.replace("-", "")}
    assert span["metadata"] == {"job_id": job_id, "status": "done", "chunk_count": 12}
