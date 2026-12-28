"""Agent tools.

Both tools return a *string* rather than structured data, because LangChain feeds
tool output straight back to the model. The string is the citation contract: it
carries the ``[Cn]`` markers that the answer must reference, so the model cannot
cite something it never saw and the citation-to-source mapping stays provable
after the fact.

Tool errors are returned as readable strings, never raised. A raised tool
exception aborts the agent turn and loses the question; a returned string lets
the model report the failure and try a different approach.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from langchain_core.tools import StructuredTool

from app.llm.prompts import CONTEXT_BLOCK_TEMPLATE
from app.models.domain import RetrievedChunk, SourceKind
from app.retrieval.hybrid import retrieve
from app.sql.generator import generate_and_execute

# Populated by the orchestrator so tools can read the current request's knobs
# without threading them through every tool call.
_CONTEXT: dict[str, Any] = {}


def set_tool_context(**kwargs: Any) -> None:
    """Set per-request retrieval options for subsequent tool calls."""
    _CONTEXT.clear()
    _CONTEXT.update(kwargs)


def get_tool_context() -> dict[str, Any]:
    return _CONTEXT


# --------------------------------------------------------------------------- #
# context rendering
# --------------------------------------------------------------------------- #
def render_context(chunks: list[RetrievedChunk], max_chars: int = 9000) -> tuple[str, list[str]]:
    """Render chunks as a numbered evidence block. Returns (text, chunk_ids)."""
    if not chunks:
        return "_No matching passages were found in the document corpus._", []

    blocks: list[str] = []
    used: list[str] = []
    budget = max_chars
    for index, chunk in enumerate(chunks, start=1):
        citation_id = index
        body = chunk.text.strip()
        if len(body) > budget:
            body = body[:budget].rsplit(" ", 1)[0] + "…"
        page_hint = f" p.{chunk.page}" if chunk.page else ""
        section_hint = f" §{chunk.section}" if chunk.section else ""
        fact_line = ""
        if chunk.source_kind == SourceKind.TABLE and chunk.row_locator:
            locator = ", ".join(
                f"{k}={v}" for k, v in chunk.row_locator.items() if not k.startswith("__")
            )
            fact_line = f"row: {locator}\n"
        block = CONTEXT_BLOCK_TEMPLATE.format(
            citation_id=citation_id,
            title=chunk.title or chunk.source_uri,
            source_uri=chunk.source_uri,
            page_hint=page_hint,
            section_hint=section_hint,
            fact_line=fact_line,
            text=body,
        )
        blocks.append(block)
        used.append(chunk.chunk_id)
        budget -= len(body)
        if budget <= 500:
            break
    return "\n".join(blocks), used


# --------------------------------------------------------------------------- #
# tool: document search
# --------------------------------------------------------------------------- #
async def _search_documents(
    query: str, top_k: int | None = None, source_kind: str = "document"
) -> str:
    """Search the document corpus (reports, memos, plans, policies, runbooks).

    Use this for narrative questions: strategy, policy, definitions, reasons,
    process. Use `query_business_data` for numbers.

    Args:
        query: the search query, in your own words
        top_k: how many passages to return (default 6)
        source_kind: "document" for prose sources, "table" for individual
            business-table rows that have been vectorized
    """
    ctx = get_tool_context()
    kind = SourceKind.TABLE if source_kind == "table" else SourceKind.DOCUMENT

    try:
        chunks, trace = await retrieve(
            query,
            top_k=top_k or ctx.get("top_k"),
            alpha=ctx.get("alpha"),
            source_kinds=[kind],
            filters=ctx.get("filters"),
        )
    except Exception as exc:
        return f"Document search failed: {type(exc).__name__}: {exc}"

    if not chunks:
        return (
            "No matching passages were found in the document corpus. "
            "Do not infer an answer; tell the user the corpus has no coverage for this."
        )

    rendered, used = render_context(chunks)
    ctx.setdefault("document_chunks", []).extend(used)
    return (
        f"Found {len(used)} passage(s) "
        f"(vector={trace.counts.get('vector', 0)}, keyword={trace.counts.get('keyword', 0)}).\n\n"
        f"{rendered}\n\n"
        "Cite these passages using their [Cn] ids."
    )


# --------------------------------------------------------------------------- #
# tool: business data
# --------------------------------------------------------------------------- #
async def _query_business_data(question: str) -> str:
    """Query live business tables (orders, customers, products, sales targets).

    Use this for anything quantitative: revenue, order counts, rankings, trends,
    segment breakdowns, target attainment, ARR.

    Args:
        question: the analytical question, stated as concretely as possible
            (include the metric, the time period and any grouping you need)
    """
    if not get_tool_context().get("allow_sql", True):
        return (
            "Data querying is disabled for this request. Answer only from document "
            "evidence and say so if the answer needs live data."
        )

    try:
        result = await generate_and_execute(question)
    except Exception as exc:
        return f"Data query failed: {type(exc).__name__}: {exc}"

    if result.error:
        return (
            f"Could not retrieve the data. Reason: {result.error}\n"
            "Do not estimate or substitute values. Tell the user the data is unavailable "
            "and why, or try rephrasing the analytical question."
        )

    if not result.rows:
        return (
            "The query ran successfully but matched no rows. "
            "Check the filters (dates, region, segment) before concluding anything."
        )

    table = result.as_table_markdown(max_rows=30)
    ctx = get_tool_context()
    ctx["sql_results"] = ctx.get("sql_results", [])
    ctx["sql_results"].append(result)
    return (
        f"Query executed ({result.row_count} row(s), {result.duration_ms} ms).\n"
        f"SQL used: {result.sql}\n\n"
        f"{table}\n\n"
        "State that SQL-derived figures come from live business data (computed values, "
        "not document text). Do NOT attach [Cn] document markers to SQL figures unless "
        "a retrieved passage [Cn] itself states that exact figure."
    )


# --------------------------------------------------------------------------- #
# tool factory
# --------------------------------------------------------------------------- #
def build_tools(*, allow_sql: bool = True) -> list[StructuredTool]:
    set_tool_context(allow_sql=allow_sql)
    tools = [
        StructuredTool.from_function(
            func=None,
            coroutine=_search_documents,
            name="search_documents",
            description=_search_documents.__doc__,
        )
    ]
    if allow_sql:
        # When SQL is disabled, do not even advertise the tool to the model;
        # hiding it is more reliable than relying on a runtime refusal message.
        tools.append(
            StructuredTool.from_function(
                func=None,
                coroutine=_query_business_data,
                name="query_business_data",
                description=_query_business_data.__doc__,
            )
        )
    return tools


def tool_usage_summary() -> dict[str, int]:
    ctx = get_tool_context()
    return {
        "document_chunks": len(ctx.get("document_chunks", [])),
        "sql_queries": len(ctx.get("sql_results", [])),
    }


def sql_statements() -> list[str]:
    return [r.sql for r in get_tool_context().get("sql_results", []) if r.sql]


def retrieved_chunk_ids() -> list[str]:
    return list(get_tool_context().get("document_chunks", []))


def _json_safe(value: Any) -> Any:
    """Render SQL scalar types (Decimal, datetime, UUID) into JSON primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


def sql_results_json() -> list[dict[str, Any]]:
    """Expose SQL result rows (capped at 50) for the demo UI's table/chart view."""
    return [
        {
            "sql": r.sql,
            "row_count": r.row_count,
            "columns": r.columns,
            "rows": [
                {k: _json_safe(v) for k, v in row.items()}
                for row in (r.rows or [])[:50]
            ],
            "duration_ms": r.duration_ms,
            "truncated": r.truncated,
            "error": r.error,
        }
        for r in get_tool_context().get("sql_results", [])
    ]


def reset_context() -> None:
    _CONTEXT.clear()


__all__ = [
    "build_tools",
    "get_tool_context",
    "render_context",
    "reset_context",
    "retrieved_chunk_ids",
    "set_tool_context",
    "sql_results_json",
    "sql_statements",
    "tool_usage_summary",
]
