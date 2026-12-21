"""Tests for Step 1.2 JWT authentication, RBAC, revocation, and spoofing protection."""

from base64 import urlsafe_b64encode
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import jwt
import pytest

from rag_assistant.api.app import create_app
from rag_assistant.api.auth import (
    MAX_PASSWORD_LENGTH,
    create_access_token,
    create_user,
    normalize_email,
)
from rag_assistant.cli import main as cli_main
from rag_assistant.config import get_settings
from rag_assistant.db import apply_migrations, get_connection
from rag_assistant.ingestion.pipeline import ingest_directory

_TEST_SECRET = "test-jwt-secret-key-with-plenty-of-entropy-123456"
_PASSWORD = "correct-horse-battery-staple"


class _EchoLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Found no authorized answer."


class _FakeRedis:
    def ping(self) -> bool:
        return True


def _login(client: TestClient, email: str, password: str = _PASSWORD) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def jwt_env(monkeypatch: pytest.MonkeyPatch) -> str:
    apply_migrations()
    monkeypatch.setenv("JWT_SECRET_KEY", _TEST_SECRET)
    get_settings.cache_clear()
    yield _TEST_SECRET
    get_settings.cache_clear()


@pytest.fixture
def tenants() -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"test_auth_a_{suffix}"
    tenant_b = f"test_auth_b_{suffix}"
    yield tenant_a, tenant_b
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
            cur.execute(
                "DELETE FROM users WHERE tenant_id = ANY(%s)",
                ([tenant_a, tenant_b],),
            )
        conn.commit()


def test_secret_key_validation(monkeypatch: pytest.MonkeyPatch, tenants: tuple[str, str]) -> None:
    tenant_a, _ = tenants
    apply_migrations()
    monkeypatch.setenv("JWT_SECRET_KEY", "too-short")
    get_settings.cache_clear()
    try:
        user = create_user(
            email=f"short_{uuid.uuid4().hex[:6]}@example.com",
            password=_PASSWORD,
            tenant_id=tenant_a,
        )
        with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
            create_access_token(user)
        with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
            with TestClient(create_app(redis_client=_FakeRedis())):
                pass
    finally:
        get_settings.cache_clear()


def test_password_bounds_whitespace_email_and_token_use(
    jwt_env: str,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    suffix = uuid.uuid4().hex[:6]
    admin_email = f"capadmin_{suffix}@example.com"
    admin = create_user(
        email=admin_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=True,
    )

    # Whitespace-only passwords rejected at hash/create time.
    with pytest.raises(ValueError, match="whitespace"):
        create_user(
            email=f"ws_{suffix}@example.com",
            password="        ",
            tenant_id=tenant_a,
        )

    # Email validation rejects malformed addresses but permits .local domains.
    assert normalize_email("Admin@Alpha.Local") == "admin@alpha.local"
    for bad_email in ["@", "a@", "@b", "a b@example.com", "a@@example.com", ""]:
        with pytest.raises(ValueError):
            normalize_email(bad_email)

    now = datetime.now(tz=timezone.utc)
    refresh_token = jwt.encode(
        {
            "sub": str(admin.user_id),
            "tenant_id": tenant_a,
            "token_use": "refresh",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
            "jti": uuid.uuid4().hex,
        },
        _TEST_SECRET,
        algorithm="HS256",
    )
    missing_use_token = jwt.encode(
        {
            "sub": str(admin.user_id),
            "tenant_id": tenant_a,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
            "jti": uuid.uuid4().hex,
        },
        _TEST_SECRET,
        algorithm="HS256",
    )

    too_long_pw = "a" * (MAX_PASSWORD_LENGTH + 1)
    with TestClient(create_app(redis_client=_FakeRedis())) as client:
        # Wrong/missing token_use rejected with 401.
        for bad_tok in (refresh_token, missing_use_token):
            assert (
                client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad_tok}"}).status_code
                == 401
            )

        # Oversized password rejected before Argon2 runs.
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": admin_email, "password": too_long_pw},
            ).status_code
            == 422
        )

        admin_headers = _login(client, admin_email)
        assert (
            client.post(
                "/api/v1/auth/users",
                json={"email": f"long_{suffix}@example.com", "password": too_long_pw},
                headers=admin_headers,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/auth/users",
                json={"email": f"blank_{suffix}@example.com", "password": "        "},
                headers=admin_headers,
            ).status_code
            == 400
        )

        # Admin without 'restricted' cannot grant 'restricted' to another user.
        escalation = client.post(
            "/api/v1/auth/users",
            json={
                "email": f"esc_{suffix}@example.com",
                "password": _PASSWORD,
                "allowed_classifications": ["public", "restricted"],
            },
            headers=admin_headers,
        )
        assert escalation.status_code == 403


def test_jwt_missing_malformed_tampered_alg_none_and_expired(
    jwt_env: str,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    user = create_user(
        email=f"tok_{uuid.uuid4().hex[:6]}@example.com",
        password=_PASSWORD,
        tenant_id=tenant_a,
    )

    wrong_secret_token = jwt.encode(
        {
            "sub": str(user.user_id),
            "tenant_id": tenant_a,
            "iat": int(datetime.now(tz=timezone.utc).timestamp()),
            "exp": int((datetime.now(tz=timezone.utc) + timedelta(minutes=5)).timestamp()),
            "jti": uuid.uuid4().hex,
        },
        "another-secret-key-that-does-not-match-32-bytes!",
        algorithm="HS256",
    )

    expired_token, _ = create_access_token(user, expires_minutes=-5)

    # Unsigned alg=none token must be rejected.
    header_b64 = urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=")
    payload_b64 = urlsafe_b64encode(
        json.dumps(
            {
                "sub": str(user.user_id),
                "tenant_id": tenant_a,
                "iat": int(datetime.now(tz=timezone.utc).timestamp()),
                "exp": int((datetime.now(tz=timezone.utc) + timedelta(minutes=5)).timestamp()),
                "jti": uuid.uuid4().hex,
            }
        ).encode()
    ).rstrip(b"=")
    alg_none_token = f"{header_b64.decode()}.{payload_b64.decode()}."

    with TestClient(create_app(redis_client=_FakeRedis())) as client:
        for bad_headers in [
            {},
            {"Authorization": "Bearer not-a-jwt"},
            {"Authorization": f"Basic {wrong_secret_token}"},
            {"Authorization": f"Bearer {wrong_secret_token}"},
            {"Authorization": f"Bearer {expired_token}"},
            {"Authorization": f"Bearer {alg_none_token}"},
        ]:
            resp = client.get("/api/v1/auth/me", headers=bad_headers)
            assert resp.status_code == 401
            assert resp.headers.get("WWW-Authenticate") == "Bearer"

        # Deprecated aliases are also protected.
        assert client.post("/ask", json={"question": "hi"}).status_code == 401
        assert client.post("/ingest", json={"path": "/tmp"}).status_code == 401


def test_login_argon2_admin_user_creation_and_revocation(
    jwt_env: str,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    suffix = uuid.uuid4().hex[:6]
    admin_email = f"admin_{suffix}@example.com"
    member_email = f"member_{suffix}@example.com"

    create_user(
        email=admin_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["employee"],
        allowed_classifications=["public", "internal"],
        is_admin=True,
    )

    # Stored hash must be Argon2id, never plaintext.
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT password_hash FROM users WHERE email = %s", (admin_email,))
        stored_hash = cur.fetchone()[0]
    assert stored_hash.startswith("$argon2id$")
    assert _PASSWORD not in stored_hash

    with TestClient(create_app(redis_client=_FakeRedis())) as client:
        # Unknown email and wrong password return the exact same 401 message.
        bad_user = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": _PASSWORD},
        )
        bad_pw = client.post(
            "/api/v1/auth/login",
            json={"email": admin_email, "password": "wrong-password"},
        )
        assert bad_user.status_code == 401
        assert bad_pw.status_code == 401
        assert bad_user.json()["detail"] == bad_pw.json()["detail"]

        admin_headers = _login(client, admin_email)
        me_resp = client.get("/api/v1/auth/me", headers=admin_headers)
        assert me_resp.status_code == 200
        assert "password_hash" not in me_resp.json()
        assert me_resp.json()["tenant_id"] == tenant_a
        assert me_resp.json()["is_admin"] is True

        # Admin cannot pass tenant_id to create a user in another tenant.
        spoof_create = client.post(
            "/api/v1/auth/users",
            json={
                "email": f"spoof_{suffix}@example.com",
                "password": _PASSWORD,
                "tenant_id": "other_tenant",
            },
            headers=admin_headers,
        )
        assert spoof_create.status_code == 422

        # Valid user creation inside admin's own tenant.
        created = client.post(
            "/api/v1/auth/users",
            json={
                "email": member_email.upper(),
                "password": _PASSWORD,
                "roles": ["Intern"],
                "allowed_classifications": ["public", "internal"],
                "is_admin": False,
            },
            headers=admin_headers,
        )
        assert created.status_code == 201
        created_data = created.json()
        assert created_data["email"] == member_email
        assert created_data["tenant_id"] == tenant_a
        assert created_data["roles"] == ["intern"]
        assert "password_hash" not in created_data

        # Duplicate email returns 409 Conflict.
        dup = client.post(
            "/api/v1/auth/users",
            json={"email": member_email, "password": _PASSWORD},
            headers=admin_headers,
        )
        assert dup.status_code == 409

        # Non-admin gets 403 on admin-only routes.
        member_headers = _login(client, member_email)
        assert (
            client.post(
                "/api/v1/auth/users",
                json={"email": f"x_{suffix}@example.com", "password": _PASSWORD},
                headers=member_headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/ingest",
                json={"path": "/tmp"},
                headers=member_headers,
            ).status_code
            == 403
        )

        # Deactivating user revokes an already-issued token immediately.
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE users SET is_active = false WHERE email = %s", (member_email,))
            conn.commit()

        assert client.get("/api/v1/auth/me", headers=member_headers).status_code == 401
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": member_email, "password": _PASSWORD},
            ).status_code
            == 401
        )


def test_cross_tenant_spoofing_and_intratenant_rbac(
    tmp_path: Path,
    jwt_env: str,
    tenants: tuple[str, str],
) -> None:
    tenant_a, tenant_b = tenants
    suffix = uuid.uuid4().hex[:6]

    alpha_public = tmp_path / "alpha_public"
    alpha_restricted = tmp_path / "alpha_restricted"
    beta_secret = tmp_path / "beta_secret"
    for d in (alpha_public, alpha_restricted, beta_secret):
        d.mkdir()

    (alpha_public / "handbook.txt").write_text(
        "Onboarding Guide\n\nAll employees complete laptop encryption setup on day one.",
        encoding="utf-8",
    )
    (alpha_restricted / "incident_keys.txt").write_text(
        "Restricted Runbook\n\nThe break-glass vault passphrase rotation window is Friday.",
        encoding="utf-8",
    )
    (beta_secret / "project_zephyr.txt").write_text(
        "Beta Secret\n\nProject Zephyr launch budget is $9.5M in Q3.",
        encoding="utf-8",
    )

    assert ingest_directory(tenant_a, alpha_public, classification="internal", allowed_roles=["intern", "security"]).done == 1
    assert ingest_directory(tenant_a, alpha_restricted, classification="restricted", allowed_roles=["security"]).done == 1
    assert ingest_directory(tenant_b, beta_secret, classification="internal", allowed_roles=["employee"]).done == 1

    intern_email = f"intern_{suffix}@example.com"
    sec_email = f"sec_{suffix}@example.com"
    create_user(
        email=intern_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["intern"],
        allowed_classifications=["public", "internal"],
    )
    create_user(
        email=sec_email,
        password=_PASSWORD,
        tenant_id=tenant_a,
        roles=["security"],
        allowed_classifications=["public", "internal", "restricted"],
    )

    with TestClient(create_app(llm_client=_EchoLLM(), redis_client=_FakeRedis())) as client:
        intern_headers = _login(client, intern_email)
        sec_headers = _login(client, sec_email)

        # Caller cannot spoof tenant_id, user_roles, or allowed_classifications.
        for spoof_payload in [
            {"question": "Project Zephyr budget?", "tenant_id": tenant_b},
            {"question": "break-glass vault", "user_roles": ["security"]},
            {"question": "break-glass vault", "allowed_classifications": ["restricted"]},
        ]:
            assert (
                client.post("/api/v1/ask", json=spoof_payload, headers=intern_headers).status_code
                == 422
            )
            assert (
                client.post("/ask", json=spoof_payload, headers=intern_headers).status_code
                == 422
            )

        # Intern asking about Tenant B secret gets 0 chunks (abstained, no citation leakage).
        cross_resp = client.post(
            "/api/v1/ask",
            json={
                "question": "Project Zephyr launch budget",
                "mode": "keyword",
                "top_k": 10,
            },
            headers=intern_headers,
        )
        assert cross_resp.status_code == 200
        assert cross_resp.json()["retrieved_count"] == 0
        assert cross_resp.json()["abstained"] is True

        # Intern cannot retrieve restricted runbook inside their own tenant.
        intern_restricted = client.post(
            "/api/v1/ask",
            json={
                "question": "break-glass vault passphrase rotation",
                "mode": "keyword",
                "top_k": 10,
            },
            headers=intern_headers,
        )
        assert intern_restricted.status_code == 200
        assert intern_restricted.json()["retrieved_count"] == 0
        assert intern_restricted.json()["abstained"] is True

        # Security user in the same tenant CAN retrieve the restricted runbook.
        sec_restricted = client.post(
            "/api/v1/ask",
            json={
                "question": "break-glass vault passphrase rotation",
                "mode": "keyword",
                "top_k": 10,
            },
            headers=sec_headers,
        )
        assert sec_restricted.status_code == 200
        assert sec_restricted.json()["retrieved_count"] >= 1


def test_seed_user_cli_password_stdin(
    monkeypatch: pytest.MonkeyPatch,
    tenants: tuple[str, str],
) -> None:
    tenant_a, _ = tenants
    email = f"cli_{uuid.uuid4().hex[:6]}@example.com"
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{_PASSWORD}\n"))
    exit_code = cli_main(
        [
            "seed-user",
            "--email",
            email,
            "--tenant",
            tenant_a,
            "--role",
            "security",
            "--classification",
            "internal",
            "--admin",
            "--password-stdin",
        ]
    )
    assert exit_code == 0

    # Duplicate seed fails cleanly with exit code 1.
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{_PASSWORD}\n"))
    dup_code = cli_main(
        [
            "seed-user",
            "--email",
            email,
            "--tenant",
            tenant_a,
            "--password-stdin",
        ]
    )
    assert dup_code == 1
