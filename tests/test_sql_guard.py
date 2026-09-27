"""SQL guard: the security boundary for the text-to-SQL path.

These are regression tests, not a demonstration. Every case that is expected to
be rejected represents a query that must never reach the database, so a failure
here is a security regression rather than a cosmetic one.
"""

from __future__ import annotations

import pytest

from app.sql.guard import SqlRejected, enforce_limit, validate_sql

# --------------------------------------------------------------------------- #
# must be rejected
# --------------------------------------------------------------------------- #
BLOCKED: list[tuple[str, str]] = [
    ("empty", ""),
    ("whitespace_only", "   \n\t  "),
    ("insert", "INSERT INTO business.orders (id) VALUES (1)"),
    ("update", "UPDATE business.orders SET total = 0"),
    ("delete", "DELETE FROM business.orders"),
    ("drop_table", "DROP TABLE business.orders"),
    ("drop_schema", "DROP SCHEMA business CASCADE"),
    ("alter", "ALTER TABLE business.orders ADD COLUMN x int"),
    ("create", "CREATE TABLE business.tmp (id int)"),
    ("truncate", "TRUNCATE business.orders"),
    ("grant", "GRANT ALL ON business.orders TO public"),
    ("stacked_statement", "SELECT 1 FROM business.orders LIMIT 1; DROP TABLE business.orders"),
    (
        "stacked_statement_no_space",
        "SELECT 1 FROM business.orders LIMIT 1;DROP TABLE business.orders",
    ),
    ("cte_with_write", "WITH x AS (DELETE FROM business.orders RETURNING *) SELECT * FROM x"),
    ("insert_select", "INSERT INTO business.orders SELECT * FROM business.orders LIMIT 1"),
    ("pg_shadow_tables", "SELECT * FROM pg_shadow LIMIT 1"),
    ("pg_authid", "SELECT * FROM pg_authid LIMIT 1"),
    ("information_schema", "SELECT * FROM information_schema.tables LIMIT 1"),
    ("public_schema", "SELECT * FROM public.some_table LIMIT 1"),
    ("cross_schema_join", "SELECT * FROM business.orders o JOIN other.thing t ON true LIMIT 1"),
    ("read_file", "SELECT pg_read_file('/etc/passwd') FROM business.orders LIMIT 1"),
    ("lo_import", "SELECT lo_import('/etc/passwd') FROM business.orders LIMIT 1"),
    ("dblink", "SELECT * FROM dblink('host=evil', $$select 1$$) AS t(x) LIMIT 1"),
    ("pg_sleep", "SELECT pg_sleep(10) FROM business.orders LIMIT 1"),
    ("set_config", "SELECT set_config('x','y',false) FROM business.orders LIMIT 1"),
    ("copy", "COPY business.orders TO '/tmp/out.csv'"),
    ("do_block", "DO $$ BEGIN PERFORM pg_sleep(1); END $$"),
    ("unknown_table", "SELECT * FROM business.secret_salaries LIMIT 1"),
    ("no_from_clause", "SELECT 1"),
    # A recursive CTE that never touches an allow-listed table serves no BI
    # purpose, and "no table referenced" is the right verdict.
    (
        "cte_only_no_table",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM t WHERE n < 3) SELECT * FROM t LIMIT 3",
    ),
    ("select_constant", "SELECT 'hello' LIMIT 1"),
    ("no_limit", "SELECT * FROM business.orders"),
    ("limit_too_large", "SELECT * FROM business.orders LIMIT 100000"),
    ("limit_negative", "SELECT * FROM business.orders LIMIT -5"),
    ("not_a_select", "VACUUM business.orders"),
    ("show", "SHOW server_version"),
    ("explain", "EXPLAIN SELECT * FROM business.orders LIMIT 1"),
]


@pytest.mark.parametrize(("label", "sql"), BLOCKED, ids=[c[0] for c in BLOCKED])
def test_blocked(label: str, sql: str) -> None:
    report = validate_sql(sql)
    assert not report.ok, f"{label!r} was allowed but must be rejected"
    assert report.reason, f"{label!r} was rejected without an explanatory reason"


# --------------------------------------------------------------------------- #
# must be allowed
# --------------------------------------------------------------------------- #
ALLOWED: list[tuple[str, str]] = [
    ("simple", "SELECT order_id, total FROM business.orders LIMIT 10"),
    ("star", "SELECT * FROM business.orders LIMIT 10"),
    ("agg", "SELECT region, SUM(total) AS revenue FROM business.orders GROUP BY region LIMIT 5"),
    ("filter", "SELECT * FROM business.orders WHERE status = 'shipped' LIMIT 20"),
    ("order_limit", "SELECT * FROM business.orders ORDER BY total DESC LIMIT 3"),
    (
        "subquery",
        "SELECT * FROM business.customers WHERE id IN (SELECT customer_id FROM business.orders LIMIT 10)",
    ),
    (
        "exists",
        "SELECT * FROM business.customers c WHERE EXISTS (SELECT 1 FROM business.orders o WHERE o.customer_id = c.id) LIMIT 10",
    ),
    (
        "case",
        "SELECT CASE WHEN total > 100 THEN 'high' ELSE 'low' END AS bucket FROM business.orders LIMIT 10",
    ),
    (
        "window",
        "SELECT order_id, RANK() OVER (ORDER BY total DESC) AS r FROM business.orders LIMIT 10",
    ),
    ("between", "SELECT * FROM business.orders WHERE total BETWEEN 10 AND 20 LIMIT 5"),
    (
        "date_trunc",
        "SELECT date_trunc('month', created_at) AS m, COUNT(*) FROM business.orders GROUP BY m LIMIT 12",
    ),
    ("quoted_ident", 'SELECT "total" FROM "business"."orders" LIMIT 5'),
    ("lowercase", "select order_id from business.orders limit 5"),
    ("ilike", "SELECT * FROM business.customers WHERE name ILIKE '%acme%' LIMIT 10"),
    # A comment containing a forbidden keyword is data, not a second statement.
    # Rejecting these would make the guard noisy enough that operators route
    # around it, so they must be allowed.
    ("line_comment_with_keyword", "SELECT 1 FROM business.orders LIMIT 1 -- union select\n"),
    ("block_comment", "SELECT 1 /* union select */ FROM business.orders LIMIT 1"),
    ("comment_before_select", "-- leading comment\nSELECT * FROM business.orders LIMIT 5"),
    # CTEs: the alias is not a table, so it must not be allow-list checked.
    (
        "cte",
        "WITH recent AS (SELECT * FROM business.orders WHERE created_at > '2025-01-01') SELECT * FROM recent LIMIT 10",
    ),
    (
        "cte_two_names",
        "WITH a AS (SELECT * FROM business.orders), b AS (SELECT * FROM a) SELECT * FROM b LIMIT 5",
    ),
    (
        "cte_materialized",
        "WITH m AS MATERIALIZED (SELECT * FROM business.orders) SELECT COUNT(*) FROM m LIMIT 5",
    ),
    (
        "cte_recursive",
        "WITH RECURSIVE chain AS (SELECT order_id FROM business.orders WHERE order_id = 1 UNION ALL SELECT o.order_id FROM business.orders o JOIN chain c ON o.order_id = c.order_id + 1) SELECT * FROM chain LIMIT 20",
    ),
    (
        "union",
        "SELECT order_id FROM business.orders LIMIT 5 UNION SELECT id FROM business.order_items LIMIT 5",
    ),
    (
        "union_all",
        "SELECT order_id FROM business.orders LIMIT 5 UNION ALL SELECT id FROM business.order_items LIMIT 5",
    ),
    ("limit_pct_bound", "SELECT * FROM business.orders LIMIT %(n)s"),
]


@pytest.mark.parametrize(("label", "sql"), ALLOWED, ids=[c[0] for c in ALLOWED])
def test_allowed(label: str, sql: str) -> None:
    report = validate_sql(sql)
    assert report.ok, f"{label!r} was rejected: {report.reason}"


# --------------------------------------------------------------------------- #
# structural guarantees
# --------------------------------------------------------------------------- #
def test_report_exposes_tables_and_statements() -> None:
    report = validate_sql("SELECT * FROM business.orders LIMIT 1")
    assert report.ok
    assert report.statements == ["SELECT * FROM business.orders LIMIT 1"]
    assert report.tables == ["business.orders"]


def test_alias_does_not_look_like_a_table() -> None:
    report = validate_sql("SELECT o.total FROM business.orders AS o LIMIT 1")
    assert report.ok
    assert report.tables == ["business.orders"]


def test_raise_for_status_raises() -> None:
    with pytest.raises(SqlRejected):
        validate_sql("DELETE FROM business.orders").raise_for_status()


def test_raise_for_status_is_silent_when_allowed() -> None:
    validate_sql("SELECT * FROM business.orders LIMIT 1").raise_for_status()


def test_max_rows_is_configurable() -> None:
    sql = "SELECT * FROM business.orders LIMIT 50"
    assert validate_sql(sql, max_rows=100).ok
    assert not validate_sql(sql, max_rows=10).ok


def test_require_limit_can_be_disabled() -> None:
    sql = "SELECT * FROM business.orders"
    assert not validate_sql(sql, require_limit=True).ok
    assert validate_sql(sql, require_limit=False).ok


def test_enforce_limit_appends_a_bounded_limit() -> None:
    out = enforce_limit("SELECT * FROM business.orders", max_rows=25)
    assert validate_sql(out).ok
    assert "LIMIT" in out.upper()


def test_enforce_limit_does_not_double_up() -> None:
    out = enforce_limit("SELECT * FROM business.orders LIMIT 3", max_rows=25)
    assert out.upper().count("LIMIT") == 1


def test_string_literal_cannot_smuggle_a_keyword() -> None:
    # "DROP TABLE" inside a literal is data, not a statement.
    report = validate_sql(
        "SELECT note FROM business.orders WHERE note = 'please DROP TABLE orders' LIMIT 5"
    )
    assert report.ok


def test_comment_cannot_smuggle_a_keyword() -> None:
    report = validate_sql("SELECT * FROM business.orders -- union select\n LIMIT 5")
    assert report.ok
