"""Retrieval evaluation metrics and baseline benchmark runner."""

from rag_assistant.evaluation.answer_metrics import (
    AnswerEvalResult,
    JudgeVerdict,
    check_abstention_accuracy,
    check_citation_validity,
    evaluate_qa_response,
    judge_answer,
    parse_judge_response,
    summarize_answer_eval,
)
from rag_assistant.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    mrr,
    recall_at_k,
)
from rag_assistant.evaluation.runner import (
    EvalCase,
    evaluate_ablation,
    evaluate_answers,
    evaluate_cases,
    load_eval_cases,
    run_ablation,
    run_answer_evaluation,
    run_evaluation,
)

__all__ = [
    "AnswerEvalResult",
    "EvalCase",
    "JudgeVerdict",
    "check_abstention_accuracy",
    "check_citation_validity",
    "evaluate_ablation",
    "evaluate_answers",
    "evaluate_cases",
    "evaluate_qa_response",
    "hit_rate_at_k",
    "judge_answer",
    "load_eval_cases",
    "mrr",
    "parse_judge_response",
    "recall_at_k",
    "run_ablation",
    "run_answer_evaluation",
    "run_evaluation",
    "summarize_answer_eval",
]
