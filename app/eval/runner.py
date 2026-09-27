"""Evaluation harness.

Runs a golden set through the full pipeline and reports metrics per case, per
category and overall, against configurable thresholds.

Design choices that matter:

* **Retrieval and generation are scored separately.** A low recall with a
  faithful answer means "the model handled the evidence well, the retriever did
  not"; a high recall with an unfaithful answer means the opposite. Collapsing
  them into one number hides which half to fix.
* **LLM judges are optional.** ``--no-llm`` gives a fully deterministic run
  (recall, MRR, nDCG, citation precision/coverage, numeric agreement) suitable
  for CI. LLM judges are opt-in because they cost money and are not
  reproducible run to run.
* **A missing expected fact fails the case.** Silent omission of a required fact
  is the failure that ships a wrong answer to a dashboard, so it is a hard fail
  rather than a partial score.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.graph import AgentContext, ask, preretrieve
from app.config import get_settings
from app.eval.dataset import EvalCase, EvalDataset, load_dataset
from app.eval.metrics import (
    EvalCaseResult,
    MetricResult,
    citation_coverage,
    citation_precision,
    ndcg_at_k,
    normalize_bool,
    numeric_agreement,
    parse_json_response,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.llm.chat import get_chat_model
from app.llm.prompts import FAITHFULNESS_SYSTEM, RELEVANCE_SYSTEM
from app.models.domain import RetrievedChunk
from app.obs.logging import log
from app.retrieval.rerank import scorer_name


@dataclass(slots=True)
class EvalReport:
    """Full result of one evaluation run."""

    dataset: str
    started_at: str
    duration_ms: int
    config: dict[str, Any] = field(default_factory=dict)
    cases: list[EvalCaseResult] = field(default_factory=list)
    aggregate: dict[str, Any] = field(default_factory=dict)
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors and all(case.passed for case in self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "config": self.config,
            "aggregate": self.aggregate,
            "by_category": self.by_category,
            "passed": self.passed,
            "errors": self.errors,
            "cases": [case.as_dict() for case in self.cases],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)

    def summary_lines(self) -> list[str]:
        lines = [
            f"dataset: {self.dataset}",
            f"cases:   {len(self.cases)}  passed: {sum(1 for c in self.cases if c.passed)}"
            f"  failed: {sum(1 for c in self.cases if not c.passed)}",
            f"time:    {self.duration_ms} ms",
            "",
            f"{'metric':<22}{'score':>10}{'gate':>10}",
            "-" * 42,
        ]
        for name, stats in self.aggregate.items():
            gate = self.config.get("thresholds", {}).get(name)
            gate_text = f">= {gate}" if gate is not None else "-"
            lines.append(f"{name:<22}{stats['mean']:>10.3f}{gate_text:>10}")
        return lines


# --------------------------------------------------------------------------- #
# LLM judges
# --------------------------------------------------------------------------- #
async def _judge(system: str, human: str) -> dict[str, Any]:
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    response = await get_chat_model().ainvoke(messages)
    raw = response.content
    if isinstance(raw, list):
        raw = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    return parse_json_response(str(raw))


async def judge_faithfulness(question: str, answer: str, evidence: str) -> tuple[bool | None, str]:
    payload = await _judge(
        FAITHFULNESS_SYSTEM, f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nEVIDENCE:\n{evidence}"
    )
    return normalize_bool(payload.get("faithful")), str(payload.get("reason", ""))


async def judge_relevance(question: str, answer: str) -> tuple[bool | None, str]:
    payload = await _judge(RELEVANCE_SYSTEM, f"QUESTION:\n{question}\n\nANSWER:\n{answer}")
    return normalize_bool(payload.get("relevant")), str(payload.get("reason", ""))


# --------------------------------------------------------------------------- #
# per-case scoring
# --------------------------------------------------------------------------- #
def _relevant_ids(case: EvalCase, chunks: list[RetrievedChunk]) -> list[str]:
    """Ids the case expects, resolved to whatever the retriever actually returned."""
    wanted = set(case.effective_relevant)
    if not wanted:
        return []
    ids: list[str] = []
    for chunk in chunks:
        haystack = {
            chunk.chunk_id,
            chunk.source_uri,
            chunk.title,
            chunk.section or "",
        }
        if haystack & wanted:
            ids.append(chunk.chunk_id)
    return ids


def score_retrieval(
    case: EvalCase, chunks: list[RetrievedChunk], retrieved_ids: list[str], k: int
) -> dict[str, MetricResult]:
    """Deterministic retrieval metrics. Skipped when the case has no labels."""
    if not case.effective_relevant:
        return {}
    relevant = _relevant_ids(case, chunks) or case.effective_relevant
    return {
        f"recall@{k}": MetricResult(
            name=f"recall@{k}", score=recall_at_k(retrieved_ids, relevant, k)
        ),
        f"precision@{k}": MetricResult(
            name=f"precision@{k}", score=precision_at_k(retrieved_ids, relevant, k)
        ),
        "mrr": MetricResult(name="mrr", score=reciprocal_rank(retrieved_ids, relevant)),
        f"ndcg@{k}": MetricResult(name=f"ndcg@{k}", score=ndcg_at_k(retrieved_ids, relevant, k)),
    }


def score_generation(
    case: EvalCase,
    answer: str,
    citation_ids: list[str],
    *,
    with_llm: bool,
    evidence: str,
) -> dict[str, MetricResult]:
    """Deterministic generation metrics plus, optionally, LLM judges."""
    out: dict[str, MetricResult] = {}

    cite_precision = citation_precision(answer, citation_ids)
    out["citation_precision"] = MetricResult(
        name="citation_precision",
        score=cite_precision,
        passed=cite_precision >= 0.9,
    )
    out["citation_coverage"] = MetricResult(
        name="citation_coverage", score=citation_coverage(answer)
    )

    if case.must_cite:
        out["must_cite"] = MetricResult(
            name="must_cite",
            score=1.0 if citation_ids else 0.0,
            passed=bool(citation_ids),
        )

    if case.reference_answer:
        agreement = numeric_agreement(answer, case.reference_answer)
        if agreement is not None:
            out["numeric_agreement"] = MetricResult(
                name="numeric_agreement", score=agreement, passed=agreement >= 0.8
            )

    if case.expected_facts:
        lowered = answer.lower()
        found = [f for f in case.expected_facts if _fact_present(f, lowered)]
        score = len(found) / len(case.expected_facts)
        out["fact_recall"] = MetricResult(name="fact_recall", score=score, passed=score >= 0.999)
        missing = [f for f in case.expected_facts if f not in found]
        if missing:
            out["fact_recall"].detail["missing"] = missing

    if case.forbidden_facts:
        lowered = answer.lower()
        leaked = [f for f in case.forbidden_facts if _fact_present(f, lowered)]
        out["no_hallucination"] = MetricResult(
            name="no_hallucination",
            score=0.0 if leaked else 1.0,
            passed=not leaked,
            detail={"leaked": leaked} if leaked else {},
        )

    _ = with_llm
    return out


def _fact_present(fact: str, lowered_answer: str) -> bool:
    """Match a fact, tolerating number formatting differences."""
    needle = fact.strip().lower()
    if needle in lowered_answer:
        return True
    from app.eval.metrics import _NUMBER  # local import: private helper by design

    numbers = _NUMBER.findall(needle)
    if not numbers:
        return False
    return all(n in lowered_answer for n in numbers)


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #
async def run_case(case: EvalCase, *, dataset: EvalDataset, with_llm: bool) -> EvalCaseResult:
    """Run one case end to end and score it."""
    context = AgentContext(
        top_k=case.top_k,
        alpha=case.alpha,
        allow_sql=True if case.allow_sql is None else case.allow_sql,
        source_kinds=case.source_kinds,
    )
    k = case.top_k or dataset.k
    result = EvalCaseResult(case_id=case.id, question=case.question, category=case.category)

    chunks: list[RetrievedChunk] = []
    try:
        chunks, _trace = await preretrieve(case.question, context)
        answer = await ask(case.question, context=context, persist=True, include_debug=False)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        log.warning("eval.case_failed", case_id=case.id, error=result.error)
        return result

    citation_ids = [c.citation_id for c in answer.citations]
    source_uris = [c.source_uri for c in answer.citations]
    result.answer = answer.answer
    result.citations = source_uris
    result.retrieved = [c.chunk_id for c in chunks]
    result.latency_ms = answer.latency_ms or 0
    result.used_sql = answer.used_sql

    evidence = "\n\n".join(f"[{i}] {c.text[:1200]}" for i, c in enumerate(chunks, 1))
    result.metrics.update(score_retrieval(case, chunks, result.retrieved, k))
    result.metrics.update(
        score_generation(case, answer.answer, citation_ids, with_llm=with_llm, evidence=evidence)
    )

    # Source-level recall: did we surface the right *documents* at all?
    if case.relevant_sources:
        hit = len(set(source_uris) & set(case.relevant_sources))
        score = hit / len(set(case.relevant_sources))
        result.metrics["source_recall"] = MetricResult(
            name="source_recall", score=score, detail={"matched": hit}
        )

    if with_llm:
        try:
            faithful, reason = await judge_faithfulness(case.question, answer.answer, evidence)
            if faithful is not None:
                result.metrics["faithfulness"] = MetricResult(
                    name="faithfulness",
                    score=1.0 if faithful else 0.0,
                    passed=faithful if case.min_faithful else None,
                    detail={"reason": reason},
                )
            relevant, reason = await judge_relevance(case.question, answer.answer)
            if relevant is not None:
                result.metrics["relevance"] = MetricResult(
                    name="relevance", score=1.0 if relevant else 0.0, detail={"reason": reason}
                )
        except Exception as exc:
            result.error = f"judge failed: {type(exc).__name__}: {exc}"

    return result


def _aggregate(results: list[EvalCaseResult], thresholds: dict[str, float]) -> dict[str, Any]:
    buckets: dict[str, list[float]] = {}
    for case in results:
        for name, metric in case.metrics.items():
            buckets.setdefault(name, []).append(metric.score)
    out: dict[str, Any] = {}
    for name, values in sorted(buckets.items()):
        gate = thresholds.get(name)
        mean = statistics.fmean(values) if values else 0.0
        entry: dict[str, Any] = {
            "mean": mean,
            "n": len(values),
            "min": min(values),
            "max": max(values),
            "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
        }
        if gate is not None:
            entry["threshold"] = gate
            entry["passed"] = mean >= gate
        out[name] = entry
    return out


async def run_evaluation(
    dataset_path: str | None = None,
    *,
    with_llm: bool = False,
    concurrency: int = 4,
    limit: int | None = None,
    persist_output: bool = True,
) -> EvalReport:
    """Evaluate the pipeline against a golden set."""
    settings = get_settings()
    path = dataset_path or settings.eval_dataset
    started = time.perf_counter()

    load = load_dataset(path)
    if load.dataset is None:
        return EvalReport(
            dataset=path,
            started_at=datetime.now(UTC).isoformat(),
            duration_ms=0,
            errors=[load.error or "unknown dataset error"],
        )

    dataset = load.dataset
    cases = dataset.cases[:limit] if limit else dataset.cases
    report = EvalReport(
        dataset=f"{dataset.name} ({path})",
        started_at=datetime.now(UTC).isoformat(),
        duration_ms=0,
        config={
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_alpha": settings.retrieval_alpha,
            "rerank_enabled": settings.rerank_enabled,
            "rerank_scorer": scorer_name(),
            "llm_judges": with_llm,
            "thresholds": dataset.thresholds,
        },
        errors=list(load.warnings),
    )

    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def guarded(case: EvalCase) -> EvalCaseResult:
        async with semaphore:
            return await run_case(case, dataset=dataset, with_llm=with_llm)

    log.info("eval.start", dataset=report.dataset, cases=len(cases), llm_judges=with_llm)
    report.cases = list(await asyncio.gather(*(guarded(c) for c in cases)))

    report.aggregate = _aggregate(report.cases, dataset.thresholds)
    for category in dataset.by_category():
        subset = [c for c in report.cases if c.category == category]
        if subset:
            report.by_category[category] = _aggregate(subset, dataset.thresholds)

    for name, stats in report.aggregate.items():
        if stats.get("passed") is False:
            report.errors.append(
                f"metric '{name}' mean {stats['mean']:.3f} below threshold {stats['threshold']}"
            )
    report.errors.extend(f"case {case.case_id} failed" for case in report.cases if not case.passed)
    report.duration_ms = int((time.perf_counter() - started) * 1000)

    if persist_output:
        _write_report(report, settings.eval_output_dir)

    log.info(
        "eval.done",
        cases=len(report.cases),
        passed=sum(1 for c in report.cases if c.passed),
        duration_ms=report.duration_ms,
        failed_metrics=len(report.errors),
    )
    return report


def _write_report(report: EvalReport, output_dir: str) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"eval-{stamp}.json"
    path.write_text(report.to_json(), encoding="utf-8")
    latest = directory / "latest.json"
    latest.write_text(report.to_json(), encoding="utf-8")
    return path


__all__ = [
    "EvalReport",
    "judge_faithfulness",
    "judge_relevance",
    "run_case",
    "run_evaluation",
    "score_generation",
    "score_retrieval",
]
