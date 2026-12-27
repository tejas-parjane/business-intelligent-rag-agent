"""Natural language -> SQL generation.

Generation and validation are interleaved: if the guard rejects a statement, the
rejection reason is fed back to the model for one corrective retry. A model that
is told *why* its SQL was blocked fixes the problem far more reliably than one
asked to try again blindly, and the retry budget is capped so a bad question
cannot burn unbounded tokens.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm.chat import get_sql_model
from app.llm.prompts import build_sql_prompt
from app.models.domain import SqlResult
from app.sql.catalog import build_catalog_prompt
from app.sql.executor import execute_sql
from app.sql.guard import validate_sql

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(?P<body>\{.*?})\s*```", re.DOTALL)
_BARE_JSON = re.compile(r"\{.*\}", re.DOTALL)
_SQL_FENCE = re.compile(r"```(?:sql)?\s*(?P<body>.*?)```", re.DOTALL | re.IGNORECASE)
# A backslash that does not begin a legal JSON escape. Models routinely emit
# \' around SQL string literals, which is invalid JSON.
_ILLEGAL_ESCAPE = re.compile(r"\\(?![\"\\/bfnrtu])")


def _loads_lenient(body: str) -> Any:
    """``json.loads`` that tolerates the invalid escapes LLMs emit.

    Wrapping SQL literals as ``status = \\'cancelled\\'`` makes the payload
    invalid JSON, and a strict parse throws the whole response away. Dropping
    the backslash of any escape outside the legal JSON set restores ``'`` while
    leaving ``\\n`` and ``\\uXXXX`` intact. Returns ``None`` if it still will not
    parse, so the caller can fall back rather than crash.
    """
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(_ILLEGAL_ESCAPE.sub("", body))
    except json.JSONDecodeError:
        return None


def extract_sql_and_explanation(raw: str) -> tuple[str | None, str | None]:
    """Pull ``(sql, explanation)`` out of a model response.

    Models return JSON, bare SQL in a fence, or SQL with a trailing comment. All
    three are handled; anything else yields ``(None, None)``.
    """
    if not raw:
        return None, None
    text = raw.strip()

    match = _JSON_BLOCK.search(text) or _BARE_JSON.search(text)
    if match:
        payload = _loads_lenient(match.group("body") if match.lastindex else match.group(0))
        if isinstance(payload, dict):
            sql = payload.get("sql")
            return (sql.strip() if isinstance(sql, str) and sql.strip() else None), payload.get(
                "explanation"
            )

    fenced = _SQL_FENCE.search(text)
    # Never hand a JSON envelope to the executor as if it were a query: an
    # unparseable response must fail the guard, not become a statement.
    if fenced and not fenced.group("body").lstrip().startswith(("{", "json")):
        return fenced.group("body").strip(), None

    if re.match(r"(?is)^\s*(select|with)\b", text):
        return text.rstrip(";").strip(), None
    return None, None


def _repair_from_guard_reason(reason: str) -> str:
    """Turn a guard rejection into corrective guidance for the model."""
    hints = {
        "not allow-listed": (
            "That table is not available. Re-check the catalog above and use only the "
            "tables listed there, schema-qualified as business.<table>."
        ),
        "forbidden keyword": (
            "Only read-only SELECT (optionally with WITH ... SELECT CTEs) is permitted. "
            "Remove all DDL/DML keywords."
        ),
        "forbidden function": (
            "That function is blocked. Use a plain aggregate instead; do not call any "
            "function that reads files, waits, or changes server state."
        ),
        "LIMIT": f"Every statement must end with LIMIT {get_settings().sql_max_rows}.",
        "not permitted": "Only SELECT is permitted.",
        "schema": "Reference tables only as business.<table>.",
        "no table": "The statement must select from at least one catalog table.",
        "multiple statement": "Return exactly one SQL statement.",
    }
    for needle, hint in hints.items():
        if needle in reason:
            return hint
    return f"The previous statement was rejected: {reason}. Rewrite it so it passes validation."


async def generate_sql(
    question: str,
    *,
    catalog: str | None = None,
    conversation_hint: str | None = None,
) -> tuple[str | None, str | None]:
    """Generate a single SELECT for ``question``.

    Returns ``(sql, explanation)``; ``sql`` is ``None`` when the model declined.
    """
    settings = get_settings()
    prompt = build_sql_prompt()
    catalog_text = catalog if catalog is not None else build_catalog_prompt()

    question_block = question
    if conversation_hint:
        question_block = f"{question}\n\nResolved context: {conversation_hint}"

    # One format pass resolves every placeholder across both messages, so the
    # {{...}} JSON example in SQL_SYSTEM survives as literal braces.
    messages = [
        HumanMessage(
            content=prompt.format(
                schema=settings.business_schema,
                max_rows=settings.sql_max_rows,
                catalog=catalog_text,
                question=question_block,
            )
        )
    ]
    response = await get_sql_model().ainvoke(messages)
    raw = response.content if hasattr(response, "content") else str(response)
    if isinstance(raw, list):  # some providers return content blocks
        raw = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in raw
        )

    sql, explanation = extract_sql_and_explanation(str(raw))
    if sql and not validate_sql(sql, require_limit=True, max_rows=settings.sql_max_rows).ok:
        return None, explanation
    return sql, explanation


async def generate_and_execute(
    question: str,
    *,
    max_retries: int = 1,
    max_rows: int | None = None,
) -> SqlResult:
    """Generate, validate and execute SQL, retrying once on a guard rejection.

    On total failure returns a :class:`SqlResult` whose ``error`` explains why,
    so the agent can tell the user it could not answer from the data rather than
    silently omitting numbers.
    """
    settings = get_settings()
    limit = max_rows if max_rows is not None else settings.sql_max_rows
    catalog = build_catalog_prompt()
    attempts: list[str] = []

    for attempt in range(max_retries + 1):
        sql, explanation = await generate_sql(
            question,
            catalog=catalog,
            conversation_hint="; ".join(attempts) or None,
        )
        if not sql:
            if attempt == max_retries:
                return SqlResult(
                    question=question,
                    sql="",
                    error="The model did not produce a query for this question.",
                    explanation=explanation,
                )
            attempts.append(
                "Your previous answer contained no usable SELECT statement. "
                "Return the JSON object with a 'sql' field."
            )
            continue

        report = validate_sql(sql, require_limit=True, max_rows=limit)
        if not report.ok:
            if attempt == max_retries:
                return SqlResult(
                    question=question,
                    sql=sql,
                    error=f"Generated SQL failed validation: {report.reason}",
                    explanation=explanation,
                )
            attempts.append(_repair_from_guard_reason(report.reason or ""))
            continue

        return await execute_sql_async_safe(
            question, report.statements[0], max_rows=limit, explain=explanation
        )

    return SqlResult(question=question, sql="", error="SQL generation failed after retries")


async def execute_sql_async_safe(
    question: str, sql: str, *, max_rows: int, explain: str | None
) -> SqlResult:
    from app.sql.executor import execute_sql_async

    return await execute_sql_async(question, sql, max_rows=max_rows, explain=explain)


def build_sql_messages(question: str, catalog: str | None = None) -> list[Any]:
    """Prompt messages for the SQL step. Exposed for prompt-versioning tests."""
    settings = get_settings()
    from app.llm.prompts import SQL_SYSTEM

    return [
        SystemMessage(
            content=SQL_SYSTEM.format(
                schema=settings.business_schema, max_rows=settings.sql_max_rows
            )
        ),
        HumanMessage(
            content=f"Catalog:\n{catalog or build_catalog_prompt()}\n\nQuestion: {question}"
        ),
    ]


__all__ = [
    "build_sql_messages",
    "execute_sql",
    "extract_sql_and_explanation",
    "generate_and_execute",
    "generate_sql",
]
