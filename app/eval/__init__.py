"""Evaluation framework: metrics, golden datasets and the run harness."""

from app.eval.dataset import EvalCase, EvalDataset, load_dataset, write_dataset
from app.eval.metrics import (
    EvalCaseResult,
    MetricResult,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.eval.runner import EvalReport, run_evaluation

__all__ = [
    "EvalCase",
    "EvalCaseResult",
    "EvalDataset",
    "EvalReport",
    "MetricResult",
    "load_dataset",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_evaluation",
    "write_dataset",
]
