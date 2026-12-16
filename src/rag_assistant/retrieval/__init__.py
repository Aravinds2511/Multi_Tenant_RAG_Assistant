"""Retrieval components for embeddings and vector similarity search."""

from rag_assistant.retrieval.embeddings import Embedder, get_embedder
from rag_assistant.retrieval.vector_search import SearchResult, search_vectors

__all__ = [
    "Embedder",
    "SearchResult",
    "get_embedder",
    "search_vectors",
]
