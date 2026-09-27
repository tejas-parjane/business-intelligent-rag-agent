"""Evaluation metrics.

Two families, deliberately kept separate because they answer different questions
and fail differently:

**Retrieval metrics** (deterministic, no LLM): recall@k, precision@k, MRR, nDCG.
These measure the retriever against labelled relevant-chunk ids. They are cheap,
reproducible, and the canary for chunking or embedding regressions.

**Generation metrics** (LLM-judged): faithfulness, answer relevance, citation
precision. These need a model, so they are noisier and more expensive. They are
also the only ones that catch a fluent, confident, *wrong* answer -- which is the
failure mode that actually damages trust in a BI tool.

``cite_precision`` is a lexical check rather than an LLM call, so it is free to
run on every query in production.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_CITATION_MARKER = re.compile(r"\[(C\d+)]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(r"-?\$?\d[\d,]*\.?\d*%?")


# --------------------------------------------------------------------------- #
# container
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class MetricResult:
    name: str
    score: float
    passed: bool | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": round(self.score, 4),
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(slots=True)
class EvalCaseResult:
    case_id: str
    question: str
    category: str
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    latency_ms: int = 0
    used_sql: bool = False
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(m.passed is not False for m in self.metrics.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "question": self.question,
            "category": self.category,
            "answer": self.answer,
            "citations": self.citations,
            "retrieved": self.retrieved,
            "used_sql": self.used_sql,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "passed": self.passed,
            "metrics": {k: v.as_dict() for k, v in self.metrics.items()},
        }


# --------------------------------------------------------------------------- #
# retrieval metrics
# --------------------------------------------------------------------------- #
def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of relevant items present in the top k. 1.0 is perfect recall."""
    if not relevant:
        return 1.0
    top = set(retrieved[:k])
    return len(top & set(relevant)) / len(set(relevant))


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the top k that is relevant. Penalises over-broad retrieval."""
    top = list(retrieved[:k])
    if not top:
        return 0.0
    return sum(1 for item in top if item in set(relevant)) / len(top)


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """1/rank of the first relevant hit; 0 if none appears."""
    target = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in target:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Normalized discounted cumulative gain with binary relevance."""
    target = set(relevant)
    if not target:
        return 1.0
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in target
    )
    ideal = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(len(target), k) + 1))
    return float(dcg / ideal) if ideal > 0 else 0.0


def hit_rate(retrieved: Sequence[str], relevant: Sequence[str], k: int = 1) -> float:
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


# --------------------------------------------------------------------------- #
# lexical / citation metrics
# --------------------------------------------------------------------------- #
def citation_precision(answer: str, valid_ids: Sequence[str]) -> float:
    """Share of citation markers in the answer that point at real evidence.

    A dangling marker means the model asserted support that was never provided,
    which is a correctness bug rather than a style problem.
    """
    markers = _CITATION_MARKER.findall(answer or "")
    if not markers:
        return 0.0
    valid = set(valid_ids)
    return sum(1 for m in markers if m in valid) / len(markers)


def citation_coverage(answer: str) -> float:
    """Share of substantive sentences that carry at least one citation marker."""
    sentences = [
        s.strip()
        for s in _SENTENCE_SPLIT.split(re.sub(r"\s+", " ", answer or ""))
        if len(s.strip()) > 30
    ]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if _CITATION_MARKER.search(s))
    return cited / len(sentences)


def _numbers(text: str) -> set[str]:
    """Numeric tokens, normalised so formatting differences do not count as errors.

    A model renders ``1250000`` as ``1,250,000`` or ``$1,250,000.00`` and the
    reference may use a different convention. Comparing raw strings would score a
    correct answer as wrong purely on digit grouping, which is the single most
    likely formatting difference and the least informative.
    """
    found: set[str] = set()
    for raw in _NUMBER.findall(text or ""):
        digits = re.sub(r"[^\d.]", "", raw)
        if not digits or digits == ".":
            continue
        try:
            value = float(digits)
        except ValueError:  # pragma: no cover - regex guarantees parseability
            continue
        # 12 and 12.0 are the same figure; percentages keep their own scale.
        found.add(f"{value:g}" + ("%" if raw.endswith("%") else ""))
    return found


def numeric_agreement(answer: str, reference: str | None) -> float | None:
    """Agreement of numeric tokens between an answer and a reference answer.

    Returns ``None`` when the reference has no numbers -- there is nothing to
    check, and scoring 1.0 would inflate the metric.
    """
    if not reference:
        return None
    expected = _numbers(reference)
    if not expected:
        return None
    produced = _numbers(answer or "")
    if not produced:
        return 0.0
    return len(expected & produced) / len(expected)


def token_f1(answer: str, reference: str) -> float:
    """Token-level F1. Useful as a cheap smoke signal, not a quality measure."""
    if not reference:
        return 0.0
    a = re.findall(r"\w+", answer.lower())
    b = re.findall(r"\w+", reference.lower())
    if not a or not b:
        return 0.0
    common = len(set(a) & set(b))
    if common == 0:
        return 0.0
    precision = common / len(set(a))
    recall = common / len(set(b))
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------- #
# LLM-judged metrics
# --------------------------------------------------------------------------- #
def parse_json_response(raw: str) -> dict[str, Any]:
    """Extract a JSON object from a model response, tolerating surrounding prose."""
    if not raw:
        return {}
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = brace.group(0) if brace else None
    if not candidate:
        return {}
    try:
        import json

        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


__all__ = [
    "EvalCaseResult",
    "MetricResult",
    "citation_coverage",
    "citation_precision",
    "hit_rate",
    "ndcg_at_k",
    "normalize_bool",
    "numeric_agreement",
    "parse_json_response",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "token_f1",
]
