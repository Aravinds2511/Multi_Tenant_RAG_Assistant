"""Tests for FastAPI endpoints, health probes, pooling, and request logging."""

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import logging
from pathlib import Path
import sys
import uuid

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
import redis

from rag_assistant.api.app import create_app
from rag_assistant.api.auth import create_user
from rag_assistant.config import Settings, get_settings
from rag_assistant.db import apply_migrations, get_connection, get_pool
from rag_assistant.generation.llm_client import LLMError
from rag_assistant.generation.prompts import ABSTENTION_ANSWER
from rag_assistant.observability.logging import JsonFormatter, request_id_var


class _FakeLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class _FakeRedis:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy

    def ping(self) -> bool:
        if not self.healthy:
            raise redis.ConnectionError("redis unavailable")
        return True


def test_health_endpoint() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "database": "ok"}

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {
            "status": "ok",
            "db": "ok",
            "pgvector": "ok",
            "redis": "ok",
        }


def test_health_live_and_ready_endpoints(monkeypatch) -> None:
    with TestClient(create_app(redis_client=_FakeRedis(healthy=True))) as client:
        live_resp = client.get("/health/live")
        assert live_resp.status_code == 200
        assert live_resp.json() == {"status": "ok"}
        assert "X-Request-ID" in live_resp.headers

        ready_resp = client.get("/health/ready")
        assert ready_resp.status_code == 200
        assert ready_resp.json() == {
            "status": "ok",
            "db": "ok",
            "pgvector": "ok",
            "redis": "ok",
        }

    # Redis down -> /health/live stays 200, /health/ready returns 503.
    with TestClient(create_app(redis_client=_FakeRedis(healthy=False))) as client:
        assert client.get("/health/live").status_code == 200
        degraded = client.get("/health/ready")
        assert degraded.status_code == 503
        assert degraded.json() == {
            "status": "degraded",
            "db": "ok",
            "pgvector": "ok",
            "redis": "error",
        }

    # DB down -> /health/live stays 200, /health/ready returns 503 without leaking DSN.
    app_module = importlib.import_module("rag_assistant.api.app")
    with TestClient(create_app(redis_client=_FakeRedis(healthy=True))) as client:
        monkeypatch.setattr(
            app_module,
            "_check_database",
            lambda: ("error", "error"),
        )
        assert client.get("/health/live").status_code == 200
        db_down = client.get("/health/ready")
        assert db_down.status_code == 503
        assert db_down.json() == {
            "status": "degraded",
            "db": "error",
            "pgvector": "error",
            "redis": "ok",
        }

    # pgvector missing -> db ok, pgvector error, 503.
    with TestClient(create_app(redis_client=_FakeRedis(healthy=True))) as client:
        monkeypatch.setattr(
            app_module,
            "_check_database",
            lambda: ("ok", "error"),
        )
        no_vec = client.get("/health/ready")
        assert no_vec.status_code == 503
        assert no_vec.json() == {
            "status": "degraded",
            "db": "ok",
            "pgvector": "error",
            "redis": "ok",
        }


def test_request_id_header_on_unhandled_500() -> None:
    app = create_app(redis_client=_FakeRedis(healthy=True))

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/boom", headers={"X-Request-ID": "req-500-check"})
    assert resp.status_code == 500
    assert resp.headers["X-Request-ID"] == "req-500-check"
    assert resp.json() == {
        "detail": "Internal server error",
        "request_id": "req-500-check",
    }


def test_pool_size_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(db_pool_min_size=5, db_pool_max_size=2)


def test_request_id_header_and_json_formatter() -> None:
    with TestClient(create_app(redis_client=_FakeRedis(healthy=True))) as client:
        echoed = client.get("/health/live", headers={"X-Request-ID": "trace-abc-123"})
        assert echoed.headers["X-Request-ID"] == "trace-abc-123"

        replaced = client.get("/health/live", headers={"X-Request-ID": "bad id with spaces"})
        assert replaced.headers["X-Request-ID"] != "bad id with spaces"
        assert len(replaced.headers["X-Request-ID"]) == 32

    formatter = JsonFormatter()
    token = request_id_var.set("req-42")
    try:
        record = logging.LogRecord(
            name="rag_assistant.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )
        record.duration_ms = 12.5
        record.request_id = "clobbered"
        record.level = "CRITICAL"
        parsed = json.loads(formatter.format(record))
    finally:
        request_id_var.reset(token)

    assert parsed["request_id"] == "req-42"
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "hello"
    assert parsed["duration_ms"] == 12.5
    assert "timestamp" in parsed

    # Exception info is serialized under "exception".
    try:
        raise ValueError("bad value")
    except ValueError:
        exc_record = logging.LogRecord(
            name="rag_assistant.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="failed",
            args=(),
            exc_info=sys.exc_info(),
        )
    exc_parsed = json.loads(formatter.format(exc_record))
    assert "ValueError: bad value" in exc_parsed["exception"]


def test_connection_pool_is_active_and_bounded() -> None:
    max_size = get_settings().db_pool_max_size

    def _fetch_backend_pid(_: int) -> int:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT pg_backend_pid()")
            return int(cur.fetchone()[0])

    with TestClient(create_app(redis_client=_FakeRedis(healthy=True))) as client:
        pool = get_pool()
        assert pool is not None
        with ThreadPoolExecutor(max_workers=min(max_size, 6)) as executor:
            pids = list(executor.map(_fetch_backend_pid, range(20)))
        assert len(set(pids)) <= max_size
        assert pool.get_stats()["requests_num"] >= 20
        assert client.get("/health/ready").status_code == 200

    assert get_pool() is None
    # Outside lifespan, get_connection() still falls back to a direct connection.
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT 1")
        assert cur.fetchone() == (1,)


def test_ingest_and_ask_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    apply_migrations()
    monkeypatch.setenv("JWT_SECRET_KEY", "test-api-secret-key-at-least-32-bytes-long!!")
    get_settings.cache_clear()
    tenant = f"test_api_{uuid.uuid4().hex[:8]}"
    email = f"admin_{uuid.uuid4().hex[:8]}@example.com"
    password = "strong-test-password-123"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "policy.txt").write_text(
        "Access Policy\n\nAll administrative SSH sessions require FIDO2 hardware tokens.",
        encoding="utf-8",
    )

    try:
        create_user(
            email=email,
            password=password,
            tenant_id=tenant,
            roles=["employee"],
            allowed_classifications=["public", "internal"],
            is_admin=True,
        )

        with TestClient(create_app()) as client:
            login_resp = client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": password},
            )
            assert login_resp.status_code == 200
            headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

            bad_ingest = client.post(
                "/api/v1/ingest",
                json={"path": str(tmp_path / "missing")},
                headers=headers,
            )
            assert bad_ingest.status_code == 400

            ingest_resp = client.post(
                "/api/v1/ingest",
                json={"path": str(corpus_dir)},
                headers=headers,
            )
            assert ingest_resp.status_code == 200
            ingest_data = ingest_resp.json()
            assert ingest_data["tenant_id"] == tenant
            assert ingest_data["done"] == 1
            assert ingest_data["failed"] == 0

        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM chunks WHERE tenant_id = %s", (tenant,))
            cid = cur.fetchone()[0]

        fake_llm = _FakeLLM(
            f"Administrative SSH sessions require FIDO2 hardware tokens [chunk:{cid}]."
        )
        with TestClient(create_app(llm_client=fake_llm)) as client:
            ask_resp = client.post(
                "/api/v1/ask",
                json={
                    "question": "What do administrative SSH sessions require?",
                    "abstention_threshold": 0.4,
                },
                headers=headers,
            )
            assert ask_resp.status_code == 200
            data = ask_resp.json()
            assert data["abstained"] is False
            assert len(data["citations"]) == 1
            assert data["citations"][0]["chunk_id"] == cid
            assert data["citations"][0]["filename"] == "policy.txt"
            assert "page" in data["citations"][0]
            assert "snippet" in data["citations"][0]

            abstain_resp = client.post(
                "/api/v1/ask",
                json={
                    "question": "What is the cafeteria pizza schedule?",
                    "abstention_threshold": 0.55,
                },
                headers=headers,
            )
            assert abstain_resp.status_code == 200
            abstain_data = abstain_resp.json()
            assert abstain_data["abstained"] is True
            assert abstain_data["answer"] == ABSTENTION_ANSWER
            assert abstain_data["citations"] == []

        failing_llm = _FakeLLM(LLMError("upstream unavailable"))
        with TestClient(create_app(llm_client=failing_llm)) as client:
            err_resp = client.post(
                "/api/v1/ask",
                json={
                    "question": "What do administrative SSH sessions require?",
                    "abstention_threshold": 0.4,
                },
                headers=headers,
            )
            assert err_resp.status_code == 502
    finally:
        get_settings.cache_clear()
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant,))
                cur.execute("DELETE FROM users WHERE tenant_id = %s", (tenant,))
            conn.commit()
