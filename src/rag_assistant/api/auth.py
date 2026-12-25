"""JWT authentication, Argon2id password hashing, user repository, and RBAC dependencies."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import logging
from typing import Any
import uuid

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from pwdlib import PasswordHash

from rag_assistant.config import get_settings
from rag_assistant.db import get_connection
from rag_assistant.retrieval.permissions import (
    DEFAULT_ALLOWED_ROLES,
    normalize_classifications,
    normalize_roles,
)

logger = logging.getLogger("rag_assistant.auth")

MIN_JWT_SECRET_BYTES = 32
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
DEFAULT_USER_CLASSIFICATIONS = ("public", "internal")

_password_hasher = PasswordHash.recommended()
_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity derived strictly from server state."""

    user_id: int
    email: str
    tenant_id: str
    roles: tuple[str, ...]
    allowed_classifications: tuple[str, ...]
    is_admin: bool


@dataclass(frozen=True)
class UserRecord:
    """Internal database user record including password hash and active flag."""

    principal: Principal
    password_hash: str
    is_active: bool


def normalize_email(email: str) -> str:
    """Normalize and validate an email address (allowing internal .local domains)."""
    normalized = email.strip().lower()
    if not normalized or any(ch.isspace() for ch in normalized) or normalized.count("@") != 1:
        raise ValueError("A valid email address is required.")
    local, _, domain = normalized.partition("@")
    if not local or not domain:
        raise ValueError("A valid email address is required.")
    return normalized


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not password or not password.strip():
        raise ValueError("Password must not be blank or whitespace-only.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at most {MAX_PASSWORD_LENGTH} characters long.")
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    return _password_hasher.verify(password, password_hash)


@lru_cache(maxsize=1)
def _get_dummy_hash() -> str:
    """Precompute a dummy Argon2id hash once to equalize timing for unknown emails."""
    return _password_hasher.hash(uuid.uuid4().hex)


def _get_jwt_secret() -> str:
    """Return the configured JWT signing secret, enforcing a minimum length."""
    secret = get_settings().jwt_secret_key
    if not secret or len(secret.encode("utf-8")) < MIN_JWT_SECRET_BYTES:
        raise RuntimeError(
            f"JWT_SECRET_KEY must be set and at least {MIN_JWT_SECRET_BYTES} bytes long."
        )
    return secret


def validate_jwt_config() -> None:
    """Fail fast if JWT signing configuration is missing or weak."""
    _get_jwt_secret()


def create_access_token(
    principal: Principal,
    *,
    expires_minutes: int | None = None,
) -> tuple[str, int]:
    """Create a signed JWT access token and return (token, expires_in_seconds)."""
    settings = get_settings()
    ttl_minutes = settings.jwt_expire_minutes if expires_minutes is None else expires_minutes
    now = datetime.now(tz=timezone.utc)
    expires_at = now + timedelta(minutes=ttl_minutes)
    payload: dict[str, Any] = {
        "sub": str(principal.user_id),
        "email": principal.email,
        "tenant_id": principal.tenant_id,
        "roles": list(principal.roles),
        "allowed_classifications": list(principal.allowed_classifications),
        "is_admin": principal.is_admin,
        "token_use": "access",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    token = jwt.encode(
        payload,
        _get_jwt_secret(),
        algorithm=settings.jwt_algorithm,
    )
    return token, ttl_minutes * 60


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify signature, algorithm, expiration, token_use, and required claims of a JWT."""
    settings = get_settings()
    payload = jwt.decode(
        token,
        _get_jwt_secret(),
        algorithms=[settings.jwt_algorithm],
        options={"require": ["sub", "exp", "iat", "jti", "tenant_id", "token_use"]},
    )
    if payload.get("token_use") != "access":
        raise jwt.InvalidTokenError("Invalid token type")
    return payload


def _row_to_user_record(row: tuple[Any, ...]) -> UserRecord:
    user_id, email, password_hash, tenant_id, roles, classifications, is_admin, is_active = row
    principal = Principal(
        user_id=int(user_id),
        email=str(email),
        tenant_id=str(tenant_id),
        roles=tuple(str(r) for r in (roles or ())),
        allowed_classifications=tuple(str(c) for c in (classifications or ())),
        is_admin=bool(is_admin),
    )
    return UserRecord(
        principal=principal,
        password_hash=str(password_hash),
        is_active=bool(is_active),
    )


def create_user(
    *,
    email: str,
    password: str,
    tenant_id: str,
    roles: list[str] | None = None,
    allowed_classifications: list[str] | None = None,
    is_admin: bool = False,
    is_active: bool = True,
    database_url: str | None = None,
) -> Principal:
    """Create a user with Argon2id-hashed password and normalized RBAC attributes."""
    norm_email = normalize_email(email)
    norm_tenant = tenant_id.strip()
    if not norm_tenant:
        raise ValueError("tenant_id must be a non-empty string.")

    if roles is None:
        norm_roles = list(DEFAULT_ALLOWED_ROLES)
    else:
        norm_roles = normalize_roles(roles)
        if not norm_roles:
            raise ValueError("roles must contain at least one role.")

    if allowed_classifications is None:
        norm_classifications = list(DEFAULT_USER_CLASSIFICATIONS)
    else:
        norm_classifications = normalize_classifications(allowed_classifications) or []
        if not norm_classifications:
            raise ValueError("allowed_classifications must contain at least one classification.")

    pw_hash = hash_password(password)

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (
                    email, password_hash, tenant_id, roles, allowed_classifications,
                    is_admin, is_active
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id, email, password_hash, tenant_id, roles,
                          allowed_classifications, is_admin, is_active
                """,
                (
                    norm_email,
                    pw_hash,
                    norm_tenant,
                    norm_roles,
                    norm_classifications,
                    is_admin,
                    is_active,
                ),
            )
            row = cur.fetchone()
        conn.commit()
    return _row_to_user_record(row).principal


def get_user_by_email(email: str, database_url: str | None = None) -> UserRecord | None:
    """Fetch a user record by normalized email."""
    try:
        norm_email = normalize_email(email)
    except ValueError:
        return None
    with get_connection(database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, email, password_hash, tenant_id, roles,
                   allowed_classifications, is_admin, is_active
            FROM users
            WHERE email = %s
            """,
            (norm_email,),
        )
        row = cur.fetchone()
    return _row_to_user_record(row) if row is not None else None


def get_user_by_id(user_id: int, database_url: str | None = None) -> UserRecord | None:
    """Fetch a user record by primary key."""
    with get_connection(database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, email, password_hash, tenant_id, roles,
                   allowed_classifications, is_admin, is_active
            FROM users
            WHERE id = %s
            """,
            (user_id,),
        )
        row = cur.fetchone()
    return _row_to_user_record(row) if row is not None else None


def authenticate_user(
    email: str,
    password: str,
    database_url: str | None = None,
) -> Principal | None:
    """Verify credentials and return the active Principal, or None on failure."""
    user = get_user_by_email(email, database_url=database_url)
    if user is None:
        verify_password(password, _get_dummy_hash())
        return None
    if not verify_password(password, user.password_hash):
        return None
    if not user.is_active:
        return None
    return user.principal


def _unauthorized(detail: str = "Invalid or missing credentials") -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> Principal:
    """Resolve and validate the authenticated Principal from the Bearer JWT + DB."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized()
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, ValueError, TypeError) as exc:
        raise _unauthorized("Invalid or expired token") from exc

    user = get_user_by_id(user_id)
    if user is None or not user.is_active:
        raise _unauthorized("User account is inactive or no longer exists")
    if user.principal.tenant_id != payload["tenant_id"]:
        raise _unauthorized("Token tenant mismatch")
    return user.principal


def require_admin(current_user: Principal = Depends(get_current_user)) -> Principal:
    """Ensure the authenticated caller has admin privileges."""
    if not current_user.is_admin:
        logger.warning(
            "auth_admin_denied",
            extra={
                "user_id": current_user.user_id,
                "tenant_id": current_user.tenant_id,
            },
        )
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return current_user
