"""Shared pytest environment defaults."""

import os

# Provide a default valid JWT secret for tests that boot the FastAPI lifespan
# (e.g. health-only tests). Auth tests can override via monkeypatch + cache_clear().
os.environ.setdefault("JWT_SECRET_KEY", "pytest-default-jwt-secret-key-32-bytes-minimum!")
