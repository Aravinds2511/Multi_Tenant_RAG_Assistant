"""Tests for Step 1.4 async ARQ ingestion worker, retries, idempotency, and /jobs API."""

import asyncio
from pathlib import Path
import tempfile
import uuid

from arq import Retry
from fastapi.testclient import TestClient
import pytest

from rag_assistant.api.app import create_app
from rag_assistant.api.auth import create_user
from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.storage.object_store import ObjectMetadata, StorageError
from rag_assistant.workers.ingest_worker import process_document_job

_TEST_SECRET = "test-worker-jwt-secret-key-at-least-32-bytes-long"
_PASSWORD = "correct-horse-battery-staple"


class _FakeRedis:
    def ping(self) -> bool:
        return True


class _EchoLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Found no authorized answer."


class _FakeObjectStore:
    def __init__(self, bucket: str = "test-worker-bucket") -> None:
        self.bucket = bucket
        self.objects: dict[str, bytes] = {}
        self.temp_paths: list[Path] = []
        self.fail_download: Exception | None = None

    def create_presigned_upload_url(
        self,
        *,
        object_key: str,
        content_type: str,
        content_length: int,
        expires_in: int,
    ) -> str:
        return f"https://storage.example/{self.bucket}/{object_key}?upload=1"

    def create_presigned_download_url(
        self,
        *,
        object_key: str,
        filename: str,
        expires_in: int,
    ) -> str:
        return f"https://storage.example/{self.bucket}/{object_key}?download=1"

    def head_object(self, object_key: str) -> ObjectMetadata | None:
        data = self.objects.get(object_key)
        if data is None:
            return None
        return ObjectMetadata(content_length=len(data), content_type="application/octet-stream")

    def download_to_temp(self, object_key: str, *, suffix: str = "") -> Path:
        if self.fail_download is not None:
            raise self.fail_download
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        path = Path(tmp.name)
        tmp.write(self.objects[object_key])
        tmp.close()
        self.temp_paths.append(path)
        return path

    def delete_object(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


def _login(client: TestClient, email: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": _PASSWORD})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    apply_migrations()
    monkeypatch.setenv("JWT_SECRET_KEY", _TEST_SECRET)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def tenants() -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"test_worker_a_{suffix}"
    tenant_b = f"test_worker_b_{suffix}"
    yield tenant_a, tenant_b
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
            cur.execute(
                "DELETE FROM tenant_state WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
            cur.execute(
                "DELETE FROM users WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
        conn.commit()


def test_async_worker_happy_path_idempotency_and_jobs_isolation(
    env: None,
    tenants: tuple[str, str],
) -> None:
    tenant_a, tenant_b = tenants
    suffix = uuid.uuid4().hex[:6]
    email_a = f"wa_{suffix}@example.com"
    email_b = f"wb_{suffix}@example.com"
    create_user(
        email=email_a,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )
    create_user(
        email=email_b,
        password=_PASSWORD,
        tenant_id=tenant_b,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )

    store = _FakeObjectStore()
    enqueued: list[tuple[str, bool]] = []

    async def _async_enqueue(job_id: str, force: bool) -> None:
        enqueued.append((job_id, force))

    app = create_app(
        llm_client=_EchoLLM(),
        redis_client=_FakeRedis(),
        object_store=store,
        job_enqueuer=_async_enqueue,
    )

    with TestClient(app) as client:
        headers_a = _login(client, email_a)
        headers_b = _login(client, email_b)

        upload = client.post(
            "/api/v1/documents/uploads",
            json={"filename": "runbook.md", "file_size_bytes": 64},
            headers=headers_a,
        )
        assert upload.status_code == 201
        doc_id = upload.json()["document_id"]
        obj_key = upload.json()["object_key"]

        store.objects[obj_key] = b"# Runbook\n\nSolaris backup keys rotate every Tuesday."
        complete = client.post(f"/api/v1/documents/{doc_id}/complete", headers=headers_a)
        assert complete.status_code == 202
        job_id = complete.json()["job_id"]
        assert enqueued == [(job_id, False)]

        # Run worker task.
        ctx = {"object_store": store, "retry_base_seconds": 1}
        outcome = asyncio.run(process_document_job(ctx, job_id, force=False))
        assert outcome["status"] == "done"
        assert outcome["chunk_count"] >= 1
        first_chunk_count = outcome["chunk_count"]

        # Temp file was cleaned up and no duplicate document row was created.
        assert all(not p.exists() for p in store.temp_paths)
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents WHERE tenant_id = %s", (tenant_a,))
            assert int(cur.fetchone()[0]) == 1

        # Jobs API returns done status for Tenant A, 404 for Tenant B.
        job_a = client.get(f"/api/v1/jobs/{job_id}", headers=headers_a)
        assert job_a.status_code == 200
        assert job_a.json()["status"] == "done"
        assert job_a.json()["chunk_count"] == first_chunk_count
        assert job_a.json()["attempts"] == 1
        assert client.get(f"/api/v1/jobs/{job_id}", headers=headers_b).status_code == 404
        assert client.get("/api/v1/jobs/not-a-uuid", headers=headers_a).status_code == 404
        assert client.get("/api/v1/jobs", headers=headers_b).json()["total"] == 0

        # Re-running the completed job is a safe no-op.
        skipped = asyncio.run(process_document_job(ctx, job_id, force=False))
        assert skipped["status"] == "done"

        # Facts are now searchable via /ask.
        ask_resp = client.post(
            "/api/v1/ask",
            json={"question": "Solaris backup keys rotate", "mode": "keyword"},
            headers=headers_a,
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["retrieved_count"] >= 1

        # Reindex (force=True) replaces chunks without duplicating them.
        reindex = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers_a)
        assert reindex.status_code == 202
        reindex_job_id = reindex.json()["job_id"]
        reindex_outcome = asyncio.run(process_document_job(ctx, reindex_job_id, force=True))
        assert reindex_outcome["status"] == "done"
        assert reindex_outcome["chunk_count"] == first_chunk_count
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE document_id = %s", (doc_id,))
            assert int(cur.fetchone()[0]) == first_chunk_count


def test_permanent_failure_no_retry_and_transient_retry_exhaustion(
    env: None,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    suffix = uuid.uuid4().hex[:6]
    email = f"fail_{suffix}@example.com"
    create_user(
        email=email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )
    store = _FakeObjectStore()
    app = create_app(
        redis_client=_FakeRedis(),
        object_store=store,
        job_enqueuer=lambda job_id, force: None,
    )

    with TestClient(app) as client:
        headers = _login(client, email)

        # 1. Corrupt PDF -> permanent failure on attempt 1 (no Retry raised).
        corrupt_up = client.post(
            "/api/v1/documents/uploads",
            json={"filename": "broken.pdf", "file_size_bytes": 16},
            headers=headers,
        )
        corrupt_doc_id = corrupt_up.json()["document_id"]
        corrupt_key = corrupt_up.json()["object_key"]
        store.objects[corrupt_key] = b"not-a-valid-pdf!"
        corrupt_complete = client.post(
            f"/api/v1/documents/{corrupt_doc_id}/complete",
            headers=headers,
        )
        corrupt_job_id = corrupt_complete.json()["job_id"]

        ctx = {"object_store": store, "retry_base_seconds": 1}
        corrupt_out = asyncio.run(process_document_job(ctx, corrupt_job_id, force=False))
        assert corrupt_out["status"] == "failed"
        job_data = client.get(f"/api/v1/jobs/{corrupt_job_id}", headers=headers).json()
        assert job_data["status"] == "failed"
        assert job_data["attempts"] == 1
        assert job_data["error_message"]
        doc_data = client.get(f"/api/v1/documents/{corrupt_doc_id}", headers=headers).json()
        assert doc_data["status"] == "failed"

        # 2. Transient S3 timeout -> raises Retry, then fails once max_attempts reached.
        flaky_up = client.post(
            "/api/v1/documents/uploads",
            json={"filename": "flaky.txt", "file_size_bytes": 16},
            headers=headers,
        )
        flaky_doc_id = flaky_up.json()["document_id"]
        flaky_key = flaky_up.json()["object_key"]
        store.objects[flaky_key] = b"hello world"
        flaky_job_id = client.post(
            f"/api/v1/documents/{flaky_doc_id}/complete",
            headers=headers,
        ).json()["job_id"]

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ingestion_jobs SET max_attempts = 2 WHERE id = %s",
                    (flaky_job_id,),
                )
            conn.commit()

        store.fail_download = StorageError("S3 timeout")
        with pytest.raises(Retry):
            asyncio.run(process_document_job(ctx, flaky_job_id, force=False))
        assert client.get(f"/api/v1/jobs/{flaky_job_id}", headers=headers).json()["status"] == "retrying"

        # Second attempt hits max_attempts=2 -> transitions to failed.
        exhausted = asyncio.run(process_document_job(ctx, flaky_job_id, force=False))
        assert exhausted["status"] == "failed"
        job_final = client.get(f"/api/v1/jobs/{flaky_job_id}", headers=headers).json()
        assert job_final["status"] == "failed"
        assert job_final["attempts"] == 2
        assert client.get(f"/api/v1/documents/{flaky_doc_id}", headers=headers).json()["status"] == "failed"


def test_enqueue_failure_marks_job_failed_and_reverts_reindex_version(
    env: None,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    suffix = uuid.uuid4().hex[:6]
    email = f"enq_{suffix}@example.com"
    create_user(
        email=email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )
    store = _FakeObjectStore()

    async def _broken_enqueue(job_id: str, force: bool) -> None:
        raise RuntimeError("Redis unreachable")

    app = create_app(
        redis_client=_FakeRedis(),
        object_store=store,
        job_enqueuer=_broken_enqueue,
    )

    with TestClient(app) as client:
        headers = _login(client, email)
        upload = client.post(
            "/api/v1/documents/uploads",
            json={"filename": "notes.txt", "file_size_bytes": 12},
            headers=headers,
        )
        doc_id = upload.json()["document_id"]
        obj_key = upload.json()["object_key"]
        store.objects[obj_key] = b"hello notes!"

        complete = client.post(f"/api/v1/documents/{doc_id}/complete", headers=headers)
        assert complete.status_code == 503

        jobs = client.get("/api/v1/jobs", params={"document_id": doc_id}, headers=headers).json()
        assert jobs["total"] == 1
        assert jobs["items"][0]["status"] == "failed"
        assert "Redis unreachable" in (jobs["items"][0]["error_message"] or "")

        # /reindex enqueue failure reverts documents.version back to 1.
        reindex = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers)
        assert reindex.status_code == 503
        assert client.get(f"/api/v1/documents/{doc_id}", headers=headers).json()["version"] == 1


def test_max_attempts_sync_skipped_chunk_count_transient_db_and_terminal_failed(
    monkeypatch: pytest.MonkeyPatch,
    env: None,
    tenants: tuple[str, str],
) -> None:
    import psycopg

    tenant_a, _ = tenants
    monkeypatch.setenv("ARQ_MAX_ATTEMPTS", "5")
    get_settings.cache_clear()

    suffix = uuid.uuid4().hex[:6]
    email = f"sync_{suffix}@example.com"
    create_user(
        email=email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )
    store = _FakeObjectStore()
    app = create_app(
        redis_client=_FakeRedis(),
        object_store=store,
        job_enqueuer=lambda job_id, force: None,
    )

    with TestClient(app) as client:
        headers = _login(client, email)
        upload = client.post(
            "/api/v1/documents/uploads",
            json={"filename": "policy.md", "file_size_bytes": 48},
            headers=headers,
        )
        doc_id = upload.json()["document_id"]
        obj_key = upload.json()["object_key"]
        store.objects[obj_key] = b"# Policy\n\nAll endpoints require TLS 1.3 minimum."

        job_id = client.post(
            f"/api/v1/documents/{doc_id}/complete",
            headers=headers,
        ).json()["job_id"]
        job_row = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
        assert job_row["max_attempts"] == 5

        # Complete normally first to establish real chunks.
        ctx = {"object_store": store, "retry_base_seconds": 1}
        first = asyncio.run(process_document_job(ctx, job_id, force=False))
        assert first["status"] == "done"
        expected_chunks = first["chunk_count"]
        assert expected_chunks >= 1

        # Re-delivering a new non-force 'ingest' job on unchanged done doc records real chunk_count.
        skipped_job_id = str(uuid.uuid4())
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ingestion_jobs (id, tenant_id, document_id, job_type, status, max_attempts)
                    VALUES (%s, %s, %s, 'ingest', 'queued', 5)
                    """,
                    (skipped_job_id, tenant_a, doc_id),
                )
            conn.commit()
        skipped_out = asyncio.run(process_document_job(ctx, skipped_job_id, force=False))
        assert skipped_out["status"] == "done"
        assert skipped_out["chunk_count"] == expected_chunks
        assert (
            client.get(f"/api/v1/jobs/{skipped_job_id}", headers=headers).json()["chunk_count"]
            == expected_chunks
        )

        # Transient DB error raised inside ingest_file() propagates as Retry when reraise_transient=True.
        db_job_id = client.post(
            f"/api/v1/documents/{doc_id}/reindex",
            headers=headers,
        ).json()["job_id"]

        class _BoomEmbedder:
            model_name = "boom"
            model_version = "1.0"
            dimensions = 384

            def validate_dimensions(self, expected: int) -> None:
                return None

            def embed_texts(self, texts: list[str]) -> list[list[float]]:
                raise psycopg.OperationalError("connection reset by peer")

        with pytest.raises(Retry):
            asyncio.run(
                process_document_job(
                    {"object_store": store, "embedder": _BoomEmbedder(), "retry_base_seconds": 1},
                    db_job_id,
                    force=True,
                )
            )
        assert client.get(f"/api/v1/jobs/{db_job_id}", headers=headers).json()["status"] == "retrying"

        # Terminal failed job is skipped safely if redelivered.
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ingestion_jobs SET status = 'failed' WHERE id = %s",
                    (db_job_id,),
                )
            conn.commit()
        skipped_failed = asyncio.run(process_document_job(ctx, db_job_id, force=True))
        assert skipped_failed["status"] == "failed"
        assert client.get(f"/api/v1/jobs/{db_job_id}", headers=headers).json()["attempts"] == 1
