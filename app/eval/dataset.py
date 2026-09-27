"""Evaluation dataset loading and schema.

A golden set is a YAML/JSON list of cases. Each case may assert at three levels,
and all are optional so a case can be as cheap or as thorough as it needs to be:

* ``relevant_chunks`` / ``relevant_sources`` -- drives deterministic retrieval
  metrics (recall@k, MRR, nDCG). This is the highest-value, lowest-cost signal.
* ``reference_answer`` -- drives lexical/numeric agreement without an LLM call.
* ``expected`` -- free-form facts or claims used for LLM-judged faithfulness.

``must_cite`` marks cases where a citationless answer should fail outright: a
question whose answer is entirely in the corpus, answered with no citation, is
the failure mode this project exists to prevent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from app.models.domain import SourceKind


class EvalCase(BaseModel):
    """One labelled evaluation question."""

    model_config = {"extra": "forbid"}

    id: str = Field(min_length=1)
    question: str = Field(min_length=3)
    category: str = "general"

    relevant_chunks: list[str] = Field(
        default_factory=list,
        description="Chunk ids expected in the top-k. Drives recall/MRR/nDCG.",
    )
    relevant_sources: list[str] = Field(
        default_factory=list,
        description="Source URIs expected to be cited. Drives source-level recall.",
    )
    reference_answer: str | None = None
    expected_facts: list[str] = Field(
        default_factory=list, description="Facts that must appear in a faithful answer."
    )
    forbidden_facts: list[str] = Field(
        default_factory=list, description="Hallucinated figures that must not appear."
    )
    must_cite: bool = False
    allow_sql: bool | None = None
    source_kinds: list[SourceKind] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    min_faithful: bool = True
    tags: list[str] = Field(default_factory=list)

    @field_validator("forbidden_facts")
    @classmethod
    def _strip_forbidden(cls, v: list[str]) -> list[str]:
        return [str(item).strip() for item in v if str(item).strip()]

    @property
    def effective_relevant(self) -> list[str]:
        return self.relevant_chunks or self.relevant_sources


class EvalDataset(BaseModel):
    """A named collection of evaluation cases."""

    name: str = "default"
    description: str = ""
    version: str = "1"
    k: int = Field(default=5, ge=1, le=50, description="Default retrieval depth for metrics.")
    thresholds: dict[str, float] = Field(
        default_factory=dict,
        description="Per-metric minimum scores. A metric absent here is not gated.",
    )
    cases: list[EvalCase] = Field(default_factory=list)

    def by_category(self) -> dict[str, list[EvalCase]]:
        out: dict[str, list[EvalCase]] = {}
        for case in self.cases:
            out.setdefault(case.category, []).append(case)
        return out

    def validate_ids(self) -> list[str]:
        """Duplicate ids would silently overwrite results in the report."""
        seen: set[str] = set()
        duplicates: list[str] = []
        for case in self.cases:
            if case.id in seen:
                duplicates.append(case.id)
            seen.add(case.id)
        return duplicates


@dataclass(slots=True)
class DatasetLoadReport:
    dataset: EvalDataset | None
    path: str
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


def load_dataset(path: str | Path) -> DatasetLoadReport:
    """Load a golden set from YAML or JSON. Never raises."""
    file_path = Path(path)
    if not file_path.exists():
        return DatasetLoadReport(
            dataset=None,
            path=str(file_path),
            error=f"dataset not found: {file_path}",
        )

    try:
        raw = file_path.read_text(encoding="utf-8")
        data: Any = (
            yaml.safe_load(raw)
            if file_path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(raw)
        )
    except Exception as exc:
        return DatasetLoadReport(
            dataset=None, path=str(file_path), error=f"failed to parse: {type(exc).__name__}: {exc}"
        )

    if isinstance(data, list):
        data = {"cases": data}
    if not isinstance(data, dict):
        return DatasetLoadReport(
            dataset=None, path=str(file_path), error="dataset must be a list or a mapping"
        )

    try:
        dataset = EvalDataset.model_validate(data)
    except Exception as exc:
        return DatasetLoadReport(dataset=None, path=str(file_path), error=f"schema error: {exc}")

    duplicates = dataset.validate_ids()
    warnings = [f"duplicate case id: {d}" for d in duplicates] if duplicates else []
    if not dataset.cases:
        warnings.append("dataset contains no cases")

    return DatasetLoadReport(dataset=dataset, path=str(file_path), warnings=warnings)


def write_dataset(dataset: EvalDataset, path: str | Path) -> Path:
    """Persist a dataset (used when scaffolding a new golden set)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.suffix.lower() in {".yaml", ".yml"}:
        file_path.write_text(
            yaml.safe_dump(dataset.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    else:
        file_path.write_text(
            json.dumps(dataset.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return file_path


__all__ = [
    "DatasetLoadReport",
    "EvalCase",
    "EvalDataset",
    "load_dataset",
    "write_dataset",
]
