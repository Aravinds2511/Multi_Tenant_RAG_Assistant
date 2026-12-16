"""Retrieval components for embeddings, vector, keyword, and hybrid search."""

from rag_assistant.retrieval.embeddings import Embedder, get_embedder
from rag_assistant.retrieval.hybrid import reciprocal_rank_fusion, search_hybrid
from rag_assistant.retrieval.keyword_search import search_keywords
from rag_assistant.retrieval.vector_search import SearchResult, search_vectors

__all__ = [
    "Embedder",
    "SearchResult",
    "get_embedder",
    "reciprocal_rank_fusion",
    "search_hybrid",
    "search_keywords",
    "search_vectors",
]
