"""Tests for Step 1.3 document lifecycle, presigned uploads, RBAC isolation, and --prune."""

from pathlib import Path
import tempfile
import uuid

from fastapi.testclient import TestClient
import pytest

from rag_assistant.api.app import create_app
from rag_assistant.api.auth import create_user
from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.pipeline import ingest_directory
from rag_assistant.storage.object_store import (
    InvalidUploadError,
    ObjectMetadata,
    UploadTooLargeError,
    build_object_key,
    sanitize_filename,
    validate_upload_metadata,
)

_TEST_SECRET = "test-docs-jwt-secret-key-at-least-32-bytes-long!"
_PASSWORD = "correct-horse-battery-staple"


class _FakeRedis:
    def ping(self) -> bool:
        return True


class _EchoLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Found no authorized answer."


class _FakeObjectStore:
    def __init__(self, bucket: str = "test-bucket") -> None:
        self.bucket = bucket
        self.objects: dict[str, bytes] = {}
        self.content_types: dict[str, str] = {}
        self.deleted_keys: list[str] = []

    def create_presigned_upload_url(
        self,
        *,
        object_key: str,
        content_type: str,
        content_length: int,
        expires_in: int,
    ) -> str:
        return f"https://storage.example/{self.bucket}/{object_key}?upload=1&exp={expires_in}"

    def create_presigned_download_url(
        self,
        *,
        object_key: str,
        filename: str,
        expires_in: int,
    ) -> str:
        return f"https://storage.example/{self.bucket}/{object_key}?download=1&exp={expires_in}"

    def head_object(self, object_key: str) -> ObjectMetadata | None:
        if object_key not in self.objects:
            return None
        return ObjectMetadata(
            content_length=len(self.objects[object_key]),
            content_type=self.content_types.get(object_key, "application/octet-stream"),
            etag='"fake-etag"',
        )

    def download_to_temp(self, object_key: str, *, suffix: str = "") -> Path:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        path = Path(tmp.name)
        tmp.write(self.objects[object_key])
        tmp.close()
        return path

    def delete_object(self, object_key: str) -> None:
        self.deleted_keys.append(object_key)
        self.objects.pop(object_key, None)


def _login(client: TestClient, email: str, password: str = _PASSWORD) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    apply_migrations()
    monkeypatch.setenv("JWT_SECRET_KEY", _TEST_SECRET)
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def tenants() -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"test_doc_a_{suffix}"
    tenant_b = f"test_doc_b_{suffix}"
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


def test_filename_and_metadata_validation() -> None:
    assert sanitize_filename("Security Policy (v2).pdf") == "Security_Policy_v2.pdf"
    assert build_object_key("alpha", "abc123", "report.pdf") == "alpha/abc123/report.pdf"

    for bad in ("", "   ", "../evil.pdf", "sub/dir.pdf", "a\\b.pdf", ".hidden.pdf", "malware.exe"):
        with pytest.raises(InvalidUploadError):
            sanitize_filename(bad)

    name, ctype = validate_upload_metadata(
        filename="notes.md",
        file_size_bytes=1024,
        content_type=None,
        max_upload_mb=1,
    )
    assert name == "notes.md"
    assert ctype == "text/markdown"

    with pytest.raises(UploadTooLargeError):
        validate_upload_metadata(
            filename="big.pdf",
            file_size_bytes=2 * 1024 * 1024,
            content_type="application/pdf",
            max_upload_mb=1,
        )

    with pytest.raises(InvalidUploadError):
        validate_upload_metadata(
            filename="doc.pdf",
            file_size_bytes=100,
            content_type="text/html",
            max_upload_mb=1,
        )


def test_presigned_upload_complete_list_reindex_and_delete(
    env: None,
    tenants: tuple[str, str],
) -> None:
    tenant_a, tenant_b = tenants
    suffix = uuid.uuid4().hex[:6]
    user_a_email = f"ua_{suffix}@example.com"
    user_b_email = f"ub_{suffix}@example.com"
    create_user(
        email=user_a_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )
    create_user(
        email=user_b_email,
        password=_PASSWORD,
        tenant_id=tenant_b,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
    )

    store = _FakeObjectStore()
    enqueued: list[tuple[str, bool]] = []
    app = create_app(
        redis_client=_FakeRedis(),
        object_store=store,
        job_enqueuer=lambda job_id, force: enqueued.append((job_id, force)),
    )

    with TestClient(app) as client:
        headers_a = _login(client, user_a_email)
        headers_b = _login(client, user_b_email)

        # Reject unsupported extension, traversal, oversized file, spoofed tenant_id, escalation.
        assert (
            client.post(
                "/api/v1/documents/uploads",
                json={"filename": "payload.exe", "file_size_bytes": 100},
                headers=headers_a,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/documents/uploads",
                json={"filename": "../secret.pdf", "file_size_bytes": 100},
                headers=headers_a,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/documents/uploads",
                json={"filename": "huge.pdf", "file_size_bytes": 2 * 1024 * 1024},
                headers=headers_a,
            ).status_code
            == 413
        )
        assert (
            client.post(
                "/api/v1/documents/uploads",
                json={"filename": "ok.pdf", "file_size_bytes": 100, "tenant_id": tenant_b},
                headers=headers_a,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/documents/uploads",
                json={
                    "filename": "secret.pdf",
                    "file_size_bytes": 100,
                    "classification": "restricted",
                },
                headers=headers_a,
            ).status_code
            == 403
        )

        # Initiate valid upload.
        upload_resp = client.post(
            "/api/v1/documents/uploads",
            json={
                "filename": "Team Handbook.md",
                "file_size_bytes": 42,
                "classification": "internal",
                "allowed_roles": ["employee"],
            },
            headers=headers_a,
        )
        assert upload_resp.status_code == 201, upload_resp.text
        upload_data = upload_resp.json()
        doc_id = upload_data["document_id"]
        object_key = upload_data["object_key"]
        assert object_key.startswith(f"{tenant_a}/")
        assert object_key.endswith("/Team_Handbook.md")
        assert upload_data["required_headers"]["Content-Type"] == "text/markdown"

        # Calling /complete before object exists in storage -> 400.
        missing_complete = client.post(
            f"/api/v1/documents/{doc_id}/complete",
            headers=headers_a,
        )
        assert missing_complete.status_code == 400
        assert "not found in storage" in missing_complete.json()["detail"].lower()

        # Simulate client PUT upload of empty (0-byte) object -> 400.
        store.objects[object_key] = b""
        empty_complete = client.post(
            f"/api/v1/documents/{doc_id}/complete",
            headers=headers_a,
        )
        assert empty_complete.status_code == 400
        assert "empty" in empty_complete.json()["detail"].lower()

        # Simulate client PUT upload to S3/MinIO.
        store.objects[object_key] = b"# Handbook\n\nAll deploys require code review."
        complete_resp = client.post(
            f"/api/v1/documents/{doc_id}/complete",
            headers=headers_a,
        )
        assert complete_resp.status_code == 202, complete_resp.text
        complete_data = complete_resp.json()
        assert complete_data["status"] == "queued"
        assert complete_data["job_type"] == "ingest"
        assert enqueued == [(complete_data["job_id"], False)]

        # Calling /complete again while job is active is idempotent (same job_id, no duplicate enqueue).
        dup_complete = client.post(
            f"/api/v1/documents/{doc_id}/complete",
            headers=headers_a,
        )
        assert dup_complete.status_code == 202
        assert dup_complete.json()["job_id"] == complete_data["job_id"]
        assert len(enqueued) == 1

        # Tenant B cannot read, list chunks, complete, reindex, or delete Tenant A's document.
        assert client.get(f"/api/v1/documents/{doc_id}", headers=headers_b).status_code == 404
        assert client.get(f"/api/v1/documents/{doc_id}/chunks", headers=headers_b).status_code == 404
        assert (
            client.post(f"/api/v1/documents/{doc_id}/complete", headers=headers_b).status_code
            == 404
        )
        assert (
            client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers_b).status_code
            == 404
        )
        assert client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b).status_code == 404

        # Tenant A lists and gets document with signed download URL.
        list_resp = client.get("/api/v1/documents", params={"status": "pending"}, headers=headers_a)
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["items"][0]["id"] == doc_id
        assert list_resp.json()["items"][0]["chunk_count"] == 0

        # Wildcard characters in filename filter are escaped literally.
        wildcard_resp = client.get("/api/v1/documents", params={"filename": "%"}, headers=headers_a)
        assert wildcard_resp.status_code == 200
        assert wildcard_resp.json()["total"] == 0

        detail_resp = client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
        assert detail_resp.status_code == 200
        assert "download=1" in detail_resp.json()["download_url"]

        # Reindex while an active job exists -> 409 Conflict.
        assert (
            client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers_a).status_code
            == 409
        )

        # Mark the ingest job done and document done -> /complete returns 409, /reindex succeeds.
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ingestion_jobs SET status = 'done' WHERE id = %s",
                    (complete_data["job_id"],),
                )
                cur.execute(
                    "UPDATE documents SET status = 'done' WHERE id = %s",
                    (doc_id,),
                )
            conn.commit()
        assert (
            client.post(f"/api/v1/documents/{doc_id}/complete", headers=headers_a).status_code
            == 409
        )

        # Reindex bumps version and enqueues forced job.
        reindex_resp = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers_a)
        assert reindex_resp.status_code == 202
        assert reindex_resp.json()["job_type"] == "reindex"
        assert enqueued[-1] == (reindex_resp.json()["job_id"], True)
        assert client.get(f"/api/v1/documents/{doc_id}", headers=headers_a).json()["version"] == 2

        # Another non-admin user in the same tenant cannot delete/reindex another user's doc,
        # and cannot upload with roles they do not hold.
        peer_email = f"peer_{suffix}@example.com"
        create_user(
            email=peer_email,
            password=_PASSWORD,
            tenant_id=tenant_a,
            roles=["employee"],
            allowed_classifications=["public", "internal"],
        )
        headers_peer = _login(client, peer_email)
        assert (
            client.delete(f"/api/v1/documents/{doc_id}", headers=headers_peer).status_code
            == 403
        )
        assert (
            client.post(f"/api/v1/documents/{doc_id}/reindex", headers=headers_peer).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/documents/uploads",
                json={
                    "filename": "role_esc.pdf",
                    "file_size_bytes": 100,
                    "allowed_roles": ["security"],
                },
                headers=headers_peer,
            ).status_code
            == 403
        )

        # Delete removes DB row (cascading jobs/chunks), bumps corpus_version, deletes S3 object.
        del_resp = client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert del_resp.json()["corpus_version"] >= 1
        assert store.deleted_keys == [object_key]
        assert object_key not in store.objects
        assert client.get(f"/api/v1/documents/{doc_id}", headers=headers_a).status_code == 404


def test_chunk_inspection_delete_disappears_from_ask_and_local_prune(
    tmp_path: Path,
    env: None,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    suffix = uuid.uuid4().hex[:6]
    email = f"owner_{suffix}@example.com"
    create_user(
        email=email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=True,
    )

    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    keep_file = doc_dir / "keep.txt"
    drop_file = doc_dir / "drop.txt"
    keep_file.write_text("Keep Doc\n\nQuantum pineapple protocol rotates on Mondays.", encoding="utf-8")
    drop_file.write_text("Drop Doc\n\nTemporary glacier memo expires today.", encoding="utf-8")

    summary = ingest_directory(tenant_a, doc_dir, classification="internal", allowed_roles=["employee"])
    assert summary.done == 2

    # Insert an S3-backed document row to ensure --prune never touches storage_backend='s3'.
    s3_key = f"{tenant_a}/s3doc/remote.md"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    tenant_id, source_uri, filename, file_type, content_hash,
                    status, classification, allowed_roles, storage_backend, object_key
                )
                VALUES (%s, %s, 'remote.md', 'md', NULL, 'pending', 'internal', ARRAY['employee'], 's3', %s)
                RETURNING id
                """,
                (tenant_a, f"s3://test-bucket/{s3_key}", s3_key),
            )
            s3_doc_id = int(cur.fetchone()[0])
        conn.commit()

    # Delete drop.txt from disk and re-ingest with prune=True.
    drop_file.unlink()
    prune_summary = ingest_directory(
        tenant_a,
        doc_dir,
        classification="internal",
        allowed_roles=["employee"],
        prune=True,
    )
    assert prune_summary.pruned == 1
    assert prune_summary.skipped == 1

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, filename FROM documents WHERE tenant_id = %s ORDER BY filename",
            (tenant_a,),
        )
        remaining = cur.fetchall()
    assert [name for _, name in remaining] == ["keep.txt", "remote.md"]
    keep_doc_id = next(int(doc_id) for doc_id, name in remaining if name == "keep.txt")
    assert any(int(doc_id) == s3_doc_id for doc_id, _ in remaining)

    store = _FakeObjectStore()
    app = create_app(llm_client=_EchoLLM(), redis_client=_FakeRedis(), object_store=store)
    with TestClient(app) as client:
        headers = _login(client, email)

        chunks_resp = client.get(f"/api/v1/documents/{keep_doc_id}/chunks", headers=headers)
        assert chunks_resp.status_code == 200
        assert chunks_resp.json()["total"] >= 1
        assert "Quantum pineapple" in chunks_resp.json()["items"][0]["content"]

        # Present in /ask before deletion.
        ask_before = client.post(
            "/api/v1/ask",
            json={"question": "Quantum pineapple protocol", "mode": "keyword"},
            headers=headers,
        )
        assert ask_before.status_code == 200
        assert ask_before.json()["retrieved_count"] >= 1

        # Delete keep.txt -> chunks cascade to 0 and facts vanish from /ask immediately.
        assert client.delete(f"/api/v1/documents/{keep_doc_id}", headers=headers).status_code == 200
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE document_id = %s", (keep_doc_id,))
            assert int(cur.fetchone()[0]) == 0

        ask_after = client.post(
            "/api/v1/ask",
            json={"question": "Quantum pineapple protocol", "mode": "keyword"},
            headers=headers,
        )
        assert ask_after.status_code == 200
        assert ask_after.json()["retrieved_count"] == 0
        assert ask_after.json()["abstained"] is True
