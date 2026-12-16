"""Local SentenceTransformer embedding wrapper with caching and normalization."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from rag_assistant.config import get_settings

BGE_V15_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def default_query_prefix(model_name: str) -> str:
    """Return the recommended query instruction prefix for known embedding models."""
    lower = model_name.lower()
    if "bge-" in lower and "v1.5" in lower:
        return BGE_V15_QUERY_PREFIX
    return ""


class Embedder:
    """Cached wrapper around a SentenceTransformer embedding model."""

    def __init__(
        self,
        model_name: str,
        model_version: str = "1.0",
        query_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.query_prefix = query_prefix
        self._model = SentenceTransformer(model_name)
        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimensions for {model_name}")
        self.dimensions: int = int(dim)

    def validate_dimensions(self, expected: int) -> None:
        """Raise ValueError if model output dimensions do not match DB schema."""
        if self.dimensions != expected:
            raise ValueError(
                f"Embedding model '{self.model_name}' produces {self.dimensions}-dim "
                f"vectors, but the database schema expects {expected} dimensions."
            )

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
        text = f"{self.query_prefix}{query}" if self.query_prefix else query
        return self.embed_texts([text])[0]


@lru_cache(maxsize=4)
def get_embedder(
    model_name: str | None = None,
    model_version: str | None = None,
    query_prefix: str | None = None,
) -> Embedder:
    """Return a cached Embedder instance configured from settings or arguments."""
    settings = get_settings()
    name = model_name or settings.embedding_model
    version = model_version or settings.embedding_version
    if query_prefix is not None:
        prefix = query_prefix
    elif settings.embedding_query_prefix is not None:
        prefix = settings.embedding_query_prefix
    else:
        prefix = default_query_prefix(name)
    return Embedder(model_name=name, model_version=version, query_prefix=prefix)
