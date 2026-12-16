"""Standard retrieval evaluation metrics: Hit Rate @ k, Recall @ k, and MRR."""

from collections.abc import Sequence


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be a positive integer.")


def hit_rate_at_k(
    retrieved_ids: Sequence[int],
    expected_ids: Sequence[int],
    k: int,
) -> float:
    """Return 1.0 if at least one expected ID appears in the top-k retrieved IDs, else 0.0."""
    _validate_k(k)
    if not expected_ids:
        return 0.0
    expected = set(expected_ids)
    return 1.0 if any(cid in expected for cid in retrieved_ids[:k]) else 0.0


def recall_at_k(
    retrieved_ids: Sequence[int],
    expected_ids: Sequence[int],
    k: int,
) -> float:
    """Return the fraction of unique expected IDs retrieved in the top-k results."""
    _validate_k(k)
    expected = set(expected_ids)
    if not expected:
        return 0.0
    hits = expected.intersection(retrieved_ids[:k])
    return len(hits) / len(expected)


def mrr(
    retrieved_ids: Sequence[int],
    expected_ids: Sequence[int],
    k: int | None = None,
) -> float:
    """Return reciprocal rank (1 / rank) of the first expected ID, or 0.0 if absent."""
    if k is not None:
        _validate_k(k)
    expected = set(expected_ids)
    if not expected:
        return 0.0
    window = retrieved_ids[:k] if k is not None else retrieved_ids
    for rank, cid in enumerate(window, start=1):
        if cid in expected:
            return 1.0 / rank
    return 0.0
