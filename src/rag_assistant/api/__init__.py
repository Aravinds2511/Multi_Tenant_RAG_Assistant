"""FastAPI service package for the RAG assistant."""

from rag_assistant.api.app import app, create_app

__all__ = ["app", "create_app"]
