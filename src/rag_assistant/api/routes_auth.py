"""Authentication and tenant-scoped user management routes."""

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
import psycopg
from pydantic import BaseModel, ConfigDict, Field

from rag_assistant.api.auth import (
    DEFAULT_USER_CLASSIFICATIONS,
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    Principal,
    authenticate_user,
    create_access_token,
    create_user,
    get_current_user,
    require_admin,
)
from rag_assistant.retrieval.permissions import normalize_classifications

logger = logging.getLogger("rag_assistant.auth")
router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    """JSON credentials payload for POST /api/v1/auth/login."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1, max_length=MAX_PASSWORD_LENGTH)


class TokenResponse(BaseModel):
    """JWT bearer token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    """Public representation of a user principal (never includes password_hash)."""

    user_id: int
    email: str
    tenant_id: str
    roles: list[str]
    allowed_classifications: list[str]
    is_admin: bool


class CreateUserRequest(BaseModel):
    """Admin payload for creating a user inside the caller's tenant."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)
    roles: list[str] = Field(default_factory=lambda: ["employee"])
    allowed_classifications: list[str] = Field(
        default_factory=lambda: list(DEFAULT_USER_CLASSIFICATIONS)
    )
    is_admin: bool = False


def _to_user_response(principal: Principal) -> UserResponse:
    return UserResponse(
        user_id=principal.user_id,
        email=principal.email,
        tenant_id=principal.tenant_id,
        roles=list(principal.roles),
        allowed_classifications=list(principal.allowed_classifications),
        is_admin=principal.is_admin,
    )


@router.post("/login", response_model=TokenResponse)
def login(request: LoginRequest) -> TokenResponse:
    """Authenticate with email/password and issue a signed JWT access token."""
    principal = authenticate_user(email=request.email, password=request.password)
    if principal is None:
        logger.warning(
            "auth_login_failed",
            extra={"email": request.email.strip().lower()},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, expires_in = create_access_token(principal)
    logger.info(
        "auth_login_succeeded",
        extra={"user_id": principal.user_id, "tenant_id": principal.tenant_id},
    )
    return TokenResponse(access_token=token, expires_in=expires_in)


@router.get("/me", response_model=UserResponse)
def me(current_user: Principal = Depends(get_current_user)) -> UserResponse:
    """Return the authenticated user's live RBAC principal claims."""
    return _to_user_response(current_user)


@router.post(
    "/users",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    request: CreateUserRequest,
    current_admin: Principal = Depends(require_admin),
) -> UserResponse:
    """Create a user strictly inside the calling admin's tenant.

    Admins may assign tenant roles freely, but cannot grant document classifications
    beyond their own allowed_classifications (least-privilege delegation).
    """
    try:
        norm_classifications = normalize_classifications(request.allowed_classifications) or []
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not norm_classifications:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="allowed_classifications must contain at least one classification.",
        )
    if not set(norm_classifications).issubset(set(current_admin.allowed_classifications)):
        logger.warning(
            "auth_privilege_escalation_denied",
            extra={
                "user_id": current_admin.user_id,
                "tenant_id": current_admin.tenant_id,
                "requested_classifications": norm_classifications,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot grant classifications exceeding your own permissions.",
        )

    try:
        created = create_user(
            email=request.email,
            password=request.password,
            tenant_id=current_admin.tenant_id,
            roles=request.roles,
            allowed_classifications=norm_classifications,
            is_admin=request.is_admin,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except psycopg.errors.UniqueViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists.",
        ) from exc
    logger.info(
        "auth_user_created",
        extra={
            "actor_user_id": current_admin.user_id,
            "created_user_id": created.user_id,
            "tenant_id": created.tenant_id,
            "is_admin": created.is_admin,
        },
    )
    return _to_user_response(created)
