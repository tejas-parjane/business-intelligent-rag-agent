"""Agent orchestration.

A LangChain 1.x ``create_agent`` loop over two tools (document search, business
data). The orchestration is deliberately thin; the real work happens in the
tools, and everything after the agent -- citation resolution, grounding
detection, confidence, logging -- happens here in plain Python so it is
testable without a model.

Flow per question:

1. Pre-retrieve the best passages up front. This does not replace the agent's
   tool calls, it gives the citation machinery a stable chunk set to resolve
   ``[Cn]`` against, and it means a model that forgets to call a tool still
   produces a citable answer rather than an uncited assertion.
2. Run the agent loop, capped at ``AGENT_MAX_ITERATIONS``.
3. Resolve citations against the retrieved chunks, dropping dangling markers.
4. Detect grounding, refusal and confidence.
5. Persist the trace.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent

from app.agent import tools as agent_tools
from app.agent.citations import (
    attach_citations,
    estimate_confidence,
    looks_like_refusal,
)
from app.config import Settings, get_settings
from app.llm.chat import get_chat_model
from app.llm.prompts import AGENT_SYSTEM
from app.models.domain import (
    Answer,
    RetrievalStrategy,
    RetrievedChunk,
    SourceKind,
    new_id,
)
from app.obs.logging import log
from app.obs.traces import build_record, persist_query
from app.retrieval.hybrid import RetrievalTrace, retrieve

# How many passages are pre-retrieved and made available for citation resolution.
PRERETRIEVE_K = 6


class AgentContext:
    """Per-request state carried through the agent turn."""

    def __init__(
        self,
        *,
        top_k: int | None = None,
        alpha: float | None = None,
        allow_sql: bool = True,
        source_kinds: Sequence[SourceKind] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> None:
        self.top_k = top_k
        self.alpha = alpha
        self.allow_sql = allow_sql
        self.source_kinds = list(source_kinds) if source_kinds else None
        self.filters = filters or {}

    def tool_kwargs(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "alpha": self.alpha,
            "allow_sql": self.allow_sql,
            "filters": self.filters,
        }


async def preretrieve(
    question: str, context: AgentContext
) -> tuple[list[RetrievedChunk], RetrievalTrace]:
    """Fetch the passages that citation markers will be resolved against."""
    try:
        return await retrieve(
            question,
            top_k=context.top_k or PRERETRIEVE_K,
            alpha=context.alpha,
            source_kinds=context.source_kinds,
            filters=context.filters,
        )
    except Exception as exc:
        log.warning("retrieval.prerelieve_failed", error=str(exc))
        return [], RetrievalTrace(
            query=question,
            strategy=RetrievalStrategy.NONE,
            alpha=context.alpha or 0.0,
            candidate_k=0,
        )


def _build_agent(settings: Settings, context: AgentContext):
    tools = agent_tools.build_tools(allow_sql=context.allow_sql)
    return create_agent(
        model=get_chat_model(),
        tools=tools,
        system_prompt=AGENT_SYSTEM,
        name="bi_rag_agent",
    )


def _collect_usage(messages: Sequence[Any]) -> dict[str, int]:
    """Sum token usage across the agent turn's model calls."""
    totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for message in messages:
        usage = getattr(message, "usage_metadata", None)
        if not isinstance(usage, dict):
            continue
        totals["calls"] += 1
        totals["prompt_tokens"] += int(usage.get("input_tokens", 0) or 0)
        totals["completion_tokens"] += int(usage.get("output_tokens", 0) or 0)
    return totals


def _final_ai_message(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if getattr(message, "type", None) == "ai" and getattr(message, "content", None):
            content = message.content
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
    return ""


async def ask(
    question: str,
    *,
    context: AgentContext | None = None,
    settings: Settings | None = None,
    persist: bool = True,
    user: str | None = None,
    include_debug: bool = False,
) -> Answer:
    """Answer ``question`` with citations, logging and grounding metadata."""
    settings = settings or get_settings()
    context = context or AgentContext()
    started = time.perf_counter()
    trace_id = new_id()

    chunks, retrieval_trace = await preretrieve(question, context)
    rendered, _ = agent_tools.render_context(chunks)

    agent_tools.reset_context()
    agent_tools.set_tool_context(**context.tool_kwargs(), prerendered=rendered)

    agent = _build_agent(settings, context)
    seed: dict[str, Any] = {"messages": [{"role": "user", "content": question}]}
    if rendered and context.source_kinds != [SourceKind.TABLE]:
        seed["messages"][0]["content"] = (
            f"{question}\n\n"
            f"Passages already retrieved for this question (cite these ids directly, "
            f"and call a tool only if they are insufficient):\n\n{rendered}"
        )

    error: str | None = None
    answer_text = ""
    messages: list[Any] = []
    try:
        result = await agent.ainvoke(
            seed,
            config={
                "recursion_limit": settings.agent_max_recursion,
                "metadata": {"trace_id": trace_id},
            },
        )
        messages = result.get("messages", []) or []
        answer_text = _final_ai_message(messages).strip()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        log.error("agent.failed", trace_id=trace_id, error=error)
        answer_text = (
            "I was unable to complete the analysis for this question. "
            "No answer has been generated from the available evidence."
        )

    cleaned, citations, _dangling = attach_citations(answer_text, chunks)
    used_sql = bool(agent_tools.sql_statements())
    strategy = (
        RetrievalStrategy.SQL
        if used_sql and not citations
        else RetrievalStrategy.HYBRID
        if used_sql and citations
        else retrieval_trace.strategy
    )
    refusal = looks_like_refusal(cleaned, chunks)
    grounded = bool(citations) and not refusal
    if refusal:
        grounded = False

    answer = Answer(
        answer=cleaned or "No answer could be produced from the available evidence.",
        citations=citations,
        strategy=strategy,
        confidence=estimate_confidence(chunks, citations, grounded=grounded, used_sql=used_sql),
        used_sql=used_sql,
        sql_statements=agent_tools.sql_statements(),
        refusal=refusal,
        grounded=grounded,
        model=settings.llm_model,
        latency_ms=int((time.perf_counter() - started) * 1000),
        trace_id=trace_id,
    )

    usage = _collect_usage(messages)
    if persist:
        persist_query(
            build_record(
                trace_id=trace_id,
                question=question,
                answer=answer,
                latency_ms=answer.latency_ms or 0,
                retrieved_scores=[c.score for c in chunks],
                retrieved_ids=[c.chunk_id for c in chunks],
                usage=usage,
                user=user,
                error=error,
            ),
            trace=retrieval_trace,
            candidates=chunks,
            selected_ids=[c.citation_id for c in citations],
        )

    log.info(
        "query.completed",
        trace_id=trace_id,
        strategy=str(strategy),
        citations=len(citations),
        grounded=grounded,
        refusal=refusal,
        used_sql=used_sql,
        latency_ms=answer.latency_ms,
        retrieved=retrieval_trace.counts,
    )

    if include_debug:
        answer.debug = {
            "retrieval": {
                "strategy": str(retrieval_trace.strategy),
                "counts": retrieval_trace.counts,
                "vector_ids": retrieval_trace.vector_ids[:20],
                "keyword_ids": retrieval_trace.keyword_ids[:20],
                "vector_error": retrieval_trace.vector_error,
                "duration_ms": retrieval_trace.duration_ms,
            },
            "tool_usage": agent_tools.tool_usage_summary(),
            "sql_results": agent_tools.sql_results_json(),
            "messages": [
                {"type": getattr(m, "type", "?"), "content": _truncate(m.content)}
                for m in messages[-12:]
            ],
            "usage": usage,
            "error": error,
        }

    return answer


def _truncate(value: Any, limit: int = 1200) -> Any:
    if isinstance(value, str):
        return value[:limit] + ("…" if len(value) > limit else "")
    if isinstance(value, list):
        return [_truncate(v, limit) for v in value[:6]]
    return value


__all__ = ["PRERETRIEVE_K", "AgentContext", "ask", "preretrieve"]
