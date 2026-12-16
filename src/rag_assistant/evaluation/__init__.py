"""Retrieval evaluation metrics and baseline benchmark runner."""

from rag_assistant.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    mrr,
    recall_at_k,
)
from rag_assistant.evaluation.runner import (
    EvalCase,
    evaluate_cases,
    load_eval_cases,
    run_evaluation,
)

__all__ = [
    "EvalCase",
    "evaluate_cases",
    "hit_rate_at_k",
    "load_eval_cases",
    "mrr",
    "recall_at_k",
    "run_evaluation",
]
