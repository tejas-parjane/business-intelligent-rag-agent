"""Text-to-SQL generation: response parsing and prompt construction.

Both cases here are regressions found by running the real generator against a
live model and a live database, which the hermetic unit suite could not see
because no API key was ever wired up end to end.
"""

from __future__ import annotations

import pytest

from app.llm.prompts import build_sql_prompt
from app.sql.generator import extract_sql_and_explanation

# --------------------------------------------------------------------------- #
# response parsing
# --------------------------------------------------------------------------- #
# Models wrap SQL string literals as \'cancelled\' when emitting JSON. That is
# not a legal JSON escape, so a strict parse discards the entire response, and
# the old fallback then treated the whole JSON envelope as the statement to run.
ESCAPED_LITERALS = r"""```json
{
  "sql": "SELECT\n  SUM(CASE WHEN business.orders.status = \'cancelled\' THEN 1 ELSE 0 END) AS cancelled_count\nFROM business.orders\nLIMIT 200;",
  "explanation": "conditional aggregation"
}
```"""


def test_parses_sql_when_model_escapes_single_quotes() -> None:
    sql, explanation = extract_sql_and_explanation(ESCAPED_LITERALS)
    assert sql is not None, "a legal-JSON failure must not discard the response"
    assert "'cancelled'" in sql
    assert explanation == "conditional aggregation"


def test_legal_json_escapes_are_preserved() -> None:
    """Repair must not eat \\n or \\uXXXX, only the illegal ones."""
    raw = r'{"sql": "SELECT a\nFROM b WHERE c = \'x\' LIMIT 1", "explanation": "e"}'
    sql, _ = extract_sql_and_explanation(raw)
    assert sql is not None
    assert "\n" in sql, "the \\n escape should still decode to a newline"
    assert "'x'" in sql


def test_unparseable_json_envelope_is_never_returned_as_sql() -> None:
    """A JSON blob that will not parse must not reach the executor as a query."""
    broken = "```json\n{ this is not json at all, not even close\n```"
    sql, _ = extract_sql_and_explanation(broken)
    assert sql is None, "malformed JSON must fail cleanly, not execute as SQL"


def test_plain_sql_fence_still_works() -> None:
    sql, explanation = extract_sql_and_explanation(
        "```sql\nSELECT 1 FROM business.orders LIMIT 1\n```"
    )
    assert sql == "SELECT 1 FROM business.orders LIMIT 1"
    assert explanation is None


def test_bare_sql_still_works() -> None:
    sql, _ = extract_sql_and_explanation("SELECT order_id FROM business.orders LIMIT 5;")
    assert sql == "SELECT order_id FROM business.orders LIMIT 5"


def test_json_null_sql_yields_none() -> None:
    sql, explanation = extract_sql_and_explanation('{"sql": null, "explanation": "no data"}')
    assert sql is None
    assert explanation == "no data"


def test_empty_response_yields_none() -> None:
    assert extract_sql_and_explanation("") == (None, None)


# --------------------------------------------------------------------------- #
# prompt construction
# --------------------------------------------------------------------------- #
# build_sql_prompt() used to pre-format SQL_SYSTEM, which un-escaped the
# {{"sql": ...}} example into real braces. The caller's format pass then read
# {"sql": ...} as a field reference and raised KeyError: '"sql"', so every
# text-to-SQL question failed before the model was ever called.
def test_prompt_renders_in_a_single_format_pass() -> None:
    from app.config import get_settings

    settings = get_settings()
    prompt = build_sql_prompt()
    rendered = prompt.format(
        schema=settings.business_schema,
        max_rows=settings.sql_max_rows,
        catalog="CATALOG",
        question="QUESTION",
    )
    assert "CATALOG" in rendered
    assert "QUESTION" in rendered
    assert settings.business_schema in rendered


def test_prompt_keeps_json_example_as_literal_braces() -> None:
    from app.config import get_settings

    settings = get_settings()
    rendered = build_sql_prompt().format(
        schema=settings.business_schema,
        max_rows=settings.sql_max_rows,
        catalog="CATALOG",
        question="QUESTION",
    )
    assert '"sql"' in rendered, "the model must still be shown the JSON output shape"
    assert "{{" not in rendered, "doubled braces leaked into the prompt"


@pytest.mark.parametrize(
    ("catalog", "question"),
    [
        ("CATALOG", "how many orders?"),
        # A catalog or question containing braces is the realistic case: the
        # substitution values must never be re-scanned as format fields.
        ('{"weird": "catalog"}', "what is {the} revenue?"),
    ],
    ids=["plain", "braces_in_values"],
)
def test_prompt_tolerates_braces_in_values(catalog: str, question: str) -> None:
    from app.config import get_settings

    settings = get_settings()
    rendered = build_sql_prompt().format(
        schema=settings.business_schema,
        max_rows=settings.sql_max_rows,
        catalog=catalog,
        question=question,
    )
    assert catalog in rendered
    assert question in rendered
