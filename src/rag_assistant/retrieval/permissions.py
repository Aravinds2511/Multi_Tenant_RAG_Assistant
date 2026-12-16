"""Shared permission normalization and SQL pre-filtering helpers."""

from typing import Any

VALID_CLASSIFICATIONS = ("public", "internal", "confidential", "restricted")
DEFAULT_ALLOWED_ROLES = ("employee",)


def normalize_classification(classification: str) -> str:
    """Validate and normalize a single document classification."""
    normalized = classification.strip().lower()
    if normalized not in VALID_CLASSIFICATIONS:
        raise ValueError(
            f"Invalid classification {classification!r}; "
            f"expected one of {', '.join(VALID_CLASSIFICATIONS)}"
        )
    return normalized


def normalize_classifications(classifications: list[str] | None) -> list[str] | None:
    """Validate and normalize a list of allowed classifications."""
    if classifications is None:
        return None
    normalized = sorted(
        {normalize_classification(c) for c in classifications if c.strip()}
    )
    return normalized


def normalize_roles(roles: list[str]) -> list[str]:
    """Normalize role names by stripping whitespace, lowercasing, deduplicating, and sorting."""
    return sorted({r.strip().lower() for r in roles if r.strip()})


def build_permission_filters(
    tenant_id: str,
    user_roles: list[str] | None = None,
    allowed_classifications: list[str] | None = None,
) -> tuple[list[str], list[Any]] | None:
    """Build mandatory SQL WHERE predicates and params for tenant/role/classification filtering.

    Returns None when the caller's permission constraints fail closed (e.g. empty role or
    classification list), indicating that no rows may be returned.
    """
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id is required for permission-aware search.")

    if user_roles is None:
        effective_roles = list(DEFAULT_ALLOWED_ROLES)
    else:
        effective_roles = normalize_roles(user_roles)
        if not effective_roles:
            return None

    effective_classifications = normalize_classifications(allowed_classifications)
    if effective_classifications is not None and not effective_classifications:
        return None

    clauses = [
        "c.tenant_id = %s",
        "d.status = 'done'",
        "d.allowed_roles && %s::text[]",
    ]
    params: list[Any] = [tenant_id.strip(), effective_roles]

    if effective_classifications is not None:
        clauses.append("d.classification = ANY(%s::text[])")
        params.append(effective_classifications)

    return clauses, params
