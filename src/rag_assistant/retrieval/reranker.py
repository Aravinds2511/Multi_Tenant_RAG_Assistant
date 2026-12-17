"""Cross-encoder reranking for two-stage retrieval."""

from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
import math
from typing import Protocol

from sentence_transformers import CrossEncoder

from rag_assistant.config import get_settings
from rag_assistant.retrieval.vector_search import SearchResult


class Reranker(Protocol):
    """Protocol for stage-2 rerankers."""

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Score (query, chunk) pairs and return the top_k results sorted descending."""
        ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Local CrossEncoder wrapper scoring (query, chunk.content) pairs."""

    def __init__(
        self,
        model_name: str,
        normalize_scores: bool = True,
    ) -> None:
        self.model_name = model_name
        self.normalize_scores = normalize_scores
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Score (query, result.content) pairs and return top_k sorted descending."""
        if top_k <= 0 or not results or not query.strip():
            return []

        pairs = [(query, res.content) for res in results]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)

        scored: list[SearchResult] = []
        for res, raw_score in zip(results, raw_scores, strict=True):
            score = _sigmoid(float(raw_score)) if self.normalize_scores else float(raw_score)
            scored.append(replace(res, score=score))

        scored.sort(key=lambda r: (-r.score, r.chunk_id))
        return scored[:top_k]


@lru_cache(maxsize=4)
def get_reranker(model_name: str | None = None) -> CrossEncoderReranker:
    """Return a cached CrossEncoderReranker instance configured from settings."""
    settings = get_settings()
    name = model_name or settings.reranker_model
    return CrossEncoderReranker(model_name=name)
