"""Agent behaviour with a stubbed model and no database.

The point of these tests is the *contract* around the model call, not the model:
citations must be enforced, the question must reach the prompt, and a missing
dependency must degrade to a refusal rather than a 500.
"""

from __future__ import annotations

import pytest

from app.models.domain import SourceKind


class StubModel:
    """Minimal stand-in for a LangChain chat model.

    Records what it was asked and replays a canned reply, so the surrounding
    orchestration can be exercised without network access.
    """

    def __init__(self, reply: str = "Net retention was 108 percent in Q3 [C1].") -> None:
        self.reply = reply
        self.calls: list[list] = []

    async def ainvoke(self, messages, *args, **kwargs):
        self.calls.append(messages)
        from langchain_core.messages import AIMessage

        return AIMessage(content=self.reply)

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def stub_model() -> StubModel:
    return StubModel()


# --------------------------------------------------------------------------- #
# answer assembly
# --------------------------------------------------------------------------- #
def test_agent_graph_compiles() -> None:
    """A graph that fails to compile is a build error, not a runtime surprise."""
    from app.agent.graph import AgentContext, _build_agent
    from app.config import get_settings

    # Compilation must not require a database connection.
    graph = _build_agent(get_settings(), AgentContext())
    assert graph is not None


def test_no_sql_flag_hides_the_sql_tool() -> None:
    from app.agent.tools import build_tools

    names = {tool.name for tool in build_tools(allow_sql=False)}
    assert names == {"search_documents"}
    assert {tool.name for tool in build_tools(allow_sql=True)} == {
        "search_documents",
        "query_business_data",
    }


def test_citation_ids_follow_retrieval_order(sample_chunks) -> None:
    from app.agent.citations import build_citations

    citations = build_citations(sample_chunks)
    assert citations["C1"].source_uri == sample_chunks[0].source_uri


def test_answer_without_evidence_refuses(sample_chunks) -> None:
    from app.agent.citations import attach_citations, looks_like_refusal

    text, citations, _ = attach_citations("I cannot answer that.", [])
    assert looks_like_refusal(text, []) is True
    assert citations == []


# --------------------------------------------------------------------------- #
# degradation
# --------------------------------------------------------------------------- #
async def test_retrieval_failure_does_not_raise() -> None:
    from app.retrieval.hybrid import retrieve

    # No database: retrieval must return empty, not raise.
    chunks, _ = await retrieve("anything", top_k=3)
    assert chunks == []


async def test_ask_without_database_returns_a_structured_answer() -> None:
    """The service must answer, not crash, when its index is empty."""
    from app.agent.graph import ask
    from app.config import get_settings

    answer = await ask(
        "What is the refund policy?",
        settings=get_settings(),
        persist=False,  # no database writes
    )
    assert answer.answer
    assert answer.trace_id
    assert answer.latency_ms >= 0
    assert 0.0 <= answer.confidence <= 1.0


async def test_ask_respects_no_sql_flag() -> None:
    from app.agent.graph import AgentContext, ask
    from app.config import get_settings

    answer = await ask(
        "What were total sales in Q3?",
        context=AgentContext(allow_sql=False),
        settings=get_settings(),
        persist=False,
    )
    assert answer.sql_statements == []


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #
def test_system_prompt_requires_citations() -> None:
    from app.llm.prompts import AGENT_SYSTEM

    lowered = AGENT_SYSTEM.lower()
    assert "cite" in lowered or "citation" in lowered
    assert "[c1]" in lowered


def test_system_prompt_forbids_inventing_evidence() -> None:
    from app.llm.prompts import AGENT_SYSTEM

    lowered = AGENT_SYSTEM.lower()
    assert "insufficient_evidence" in lowered or "not contain" in lowered


def test_context_block_renders_citations() -> None:
    from app.llm.prompts import CONTEXT_BLOCK_TEMPLATE

    rendered = CONTEXT_BLOCK_TEMPLATE.format(
        citation_id=1,
        title="Retention Analysis FY2025",
        source_uri="retention.md",
        page_hint="",
        section_hint=" §Summary",
        fact_line="",
        text="Net retention was 108 percent.",
    )
    assert "[C1]" in rendered
    assert "retention.md" in rendered
    assert "Summary" in rendered
    assert "108" in rendered


def test_render_context_and_attach_citations_agree_on_ids() -> None:
    """Rendered blocks must label passages [C1], [C2] so the model's markers resolve."""
    from app.agent.citations import attach_citations
    from app.agent.tools import render_context
    from app.models.domain import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            text=f"Evidence {i}.",
            score=1.0,
            source_kind=SourceKind.DOCUMENT,
            source_uri=f"doc{i}.md",
            title=f"Doc {i}",
        )
        for i in (1, 2)
    ]
    rendered, _ = render_context(chunks)
    first_line = rendered.splitlines()[0]
    assert first_line.startswith("[C1] "), first_line
    assert "[CC1]" not in rendered

    cleaned, citations, dangling = attach_citations("Claim [C1] and more [C2].", chunks)
    assert len(citations) == 2
    assert dangling == []
    assert "[C1]" in cleaned and "[C2]" in cleaned


def test_sql_results_json_serializes_rows_and_caps_payload() -> None:
    """Debug SQL results must be JSON-safe (Decimal/datetime) and row-capped."""
    import json
    from datetime import UTC, datetime
    from decimal import Decimal

    from app.agent.tools import reset_context, set_tool_context, sql_results_json
    from app.models.domain import SqlResult

    now = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        {"region": "EMEA", "revenue": Decimal("12.50"), "created_at": now, "note": None}
        for _ in range(60)
    ]
    try:
        set_tool_context(
            sql_results=[
                SqlResult(
                    question="q",
                    sql="SELECT region, revenue FROM orders LIMIT 200",
                    columns=["region", "revenue", "created_at", "note"],
                    rows=rows,
                    row_count=60,
                    duration_ms=12,
                    truncated=True,
                )
            ]
        )
        out = sql_results_json()
        assert len(out) == 1
        assert len(out[0]["rows"]) == 50
        first = out[0]["rows"][0]
        assert first["revenue"] == 12.5 and isinstance(first["revenue"], float)
        assert isinstance(first["created_at"], str)
        assert first["note"] is None
        assert out[0]["row_count"] == 60
        json.dumps(out)  # must not raise TypeError
    finally:
        reset_context()


def test_context_block_tolerates_empty_facts() -> None:
    from app.llm.prompts import CONTEXT_BLOCK_TEMPLATE

    rendered = CONTEXT_BLOCK_TEMPLATE.format(
        citation_id=1,
        title="T",
        source_uri="u",
        page_hint="",
        section_hint="",
        fact_line="",
        text="",
    )
    assert isinstance(rendered, str)


def test_sql_prompt_demands_a_limit_and_a_select() -> None:
    from app.llm.prompts import SQL_SYSTEM

    lowered = SQL_SYSTEM.lower()
    assert "select" in lowered
    assert "limit" in lowered


# --------------------------------------------------------------------------- #
# source-kind filtering
# --------------------------------------------------------------------------- #
def test_source_kind_values_are_stable() -> None:
    assert SourceKind.DOCUMENT.value == "document"
    assert SourceKind.TABLE.value == "table"


def test_table_chunks_carry_a_row_locator() -> None:
    from app.models.domain import RetrievedChunk

    chunk = RetrievedChunk(
        chunk_id="t1",
        text="Order 7 total 1200",
        score=0.02,
        vector_score=0.02,
        keyword_score=None,
        source_kind=SourceKind.TABLE,
        source_uri="business://orders",
        title="Orders",
        row_locator={"table": "orders", "primary_key": {"order_id": 7}},
    )
    citation = chunk.to_citation("C1")
    assert citation.row_locator == {"table": "orders", "primary_key": {"order_id": 7}}
