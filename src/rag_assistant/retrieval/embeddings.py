"""Local SentenceTransformer embedding wrapper with caching and normalization."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from rag_assistant.config import get_settings


class Embedder:
    """Cached wrapper around a SentenceTransformer embedding model."""

    def __init__(self, model_name: str, model_version: str = "1.0") -> None:
        self.model_name = model_name
        self.model_version = model_version
        self._model = SentenceTransformer(model_name)
        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimensions for {model_name}")
        self.dimensions: int = int(dim)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed a batch of texts into L2-normalized float vectors."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query into an L2-normalized float vector."""
        if not query.strip():
            raise ValueError("Cannot embed an empty query.")
        return self.embed_texts([query])[0]


@lru_cache(maxsize=4)
def get_embedder(
    model_name: str | None = None,
    model_version: str | None = None,
) -> Embedder:
    """Return a cached Embedder instance configured from settings or arguments."""
    settings = get_settings()
    name = model_name or settings.embedding_model
    version = model_version or settings.embedding_version
    return Embedder(model_name=name, model_version=version)


def format_vector_literal(vector: list[float]) -> str:
    """Format a float vector as a pgvector literal string."""
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"
