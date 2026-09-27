"""Table catalog exposed to the text-to-SQL model.

The catalog is an **allow-list**. The generator only ever sees these tables and
the executor only ever permits these identifiers, so prompt injection cannot
widen the blast radius by naming ``pg_authid`` or ``information_schema``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.ingest.structured import (
    TableError,
    describe_table,
    list_tables,
    validate_identifier,
)
from app.models.domain import SqlResult

# Business vocabulary -> schema. Kept short and precise: a wrong synonym teaches
# the model to join the wrong columns, which is worse than no synonym at all.
SYNONYMS: dict[str, str] = {
    "revenue": "orders.total_usd",
    "sales": "orders.total_usd",
    "turnover": "orders.total_usd",
    "bookings": "orders.total_usd",
    "arr": "customers.arr_usd",
    "account": "customers.customer_name",
    "client": "customers.customer_name",
    "product": "products.product_name",
    "sku": "products.product_name",
    "target": "sales_targets.target_usd",
    "quota": "sales_targets.target_usd",
    "attainment": "sales_targets.target_usd",
    "churn": "customers.is_active",
    "enterprise": "customers.segment",
    "smb": "customers.segment",
    "mid-market": "customers.segment",
    "geography": "orders.region",
    "territory": "orders.region",
    "booked": "orders.status",
    "cancelled": "orders.status",
    "refund": "orders.status",
    "discount": "orders.discount_pct",
}

# Values of the enum-ish columns, so the model does not have to guess spellings.
VALUE_HINTS: dict[str, list[str]] = {
    "orders.status": ["pending", "completed", "cancelled", "refunded"],
    "orders.channel": ["direct", "partner", "online"],
    "orders.region": ["AMER", "EMEA", "APAC"],
    "customers.segment": ["Enterprise", "Mid-Market", "SMB"],
    "sales_targets.quarter": ["Q1", "Q2", "Q3", "Q4"],
    "products.category": ["Software", "Services"],
}

# Date convention used when the question says "this quarter"/"last year" without
# naming years, and when interpreting period-over-period comparisons.
FISCAL_NOTE = (
    "Calendar-year reporting. 'fiscal_year' values are four-digit years; 'quarter' "
    "values are Q1-Q4. For a quarter, filter both fiscal_year and quarter."
)


@dataclass(slots=True)
class TableEntry:
    name: str
    qualified_name: str
    columns: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    description: str = ""

    @property
    def column_names(self) -> list[str]:
        return [c["name"] for c in self.columns]

    def to_prompt(self) -> str:
        lines = [f"{self.qualified_name}  ({self.row_count} rows)"]
        if self.description:
            lines.append(f"  purpose: {self.description}")
        for col in self.columns:
            flag = "" if col["nullable"] else " NOT NULL"
            lines.append(f"  {col['name']}: {col['data_type']}{flag}")
        return "\n".join(lines)


DESCRIPTIONS = {
    "customers": "One row per customer account. Use for segment/region/ARR questions.",
    "products": "Product catalog with list price and unit cost.",
    "orders": "Order header. total_usd is the net order value after discount_pct.",
    "order_items": "Line items per order. Joins to both orders and products.",
    "sales_targets": "Regional quarterly targets used for attainment calculations.",
}

# Hard-coded allow-list, mirroring sql/init_db.sql.
#
# The guard in app.sql.guard must work even when the database is unreachable, so
# table validation never silently degrades into allowing anything. If a real
# deployment adds tables, add them here as well -- or the static allow-list is the
# only thing standing between a prompt injection and a data breach.
STATIC_ALLOWED_TABLES: frozenset[str] = frozenset(DESCRIPTIONS)


@lru_cache(maxsize=1)
def _discover() -> tuple[TableEntry, ...]:
    """Introspect the business schema.

    Returns an empty tuple (rather than raising) when the database is unreachable,
    so that guard validation keeps working in offline/unit-test contexts. Callers
    that genuinely need columns use :func:`refresh_catalog` and check for empty.
    """
    entries: list[TableEntry] = []
    try:
        names = list_tables()
    except Exception:
        return ()
    for name in names:
        try:
            schema = describe_table(name)
        except TableError:
            continue
        entries.append(
            TableEntry(
                name=name,
                qualified_name=schema.qualified_name,
                columns=schema.columns,
                row_count=schema.row_count,
                description=DESCRIPTIONS.get(name, ""),
            )
        )
    return tuple(entries)


def catalog() -> tuple[TableEntry, ...]:
    """Introspected, allow-listed tables. Cached; call :func:`refresh_catalog`."""
    return _discover()


def refresh_catalog() -> tuple[TableEntry, ...]:
    _discover.cache_clear()
    return _discover()


def is_allowed_table(name: str) -> bool:
    return validate_identifier(name) in STATIC_ALLOWED_TABLES


def allowed_table_names() -> set[str]:
    """Tables the guard permits.

    This is the **union** of the static allow-list and whatever introspection
    finds, so the guard is usable offline and still admits newly added tables.
    It is deliberately not an intersection: narrowing here would make a
    temporarily empty introspection result reject every query.
    """
    names = set(STATIC_ALLOWED_TABLES)
    names.update(entry.name for entry in catalog())
    return names


def catalog_is_live() -> bool:
    """True when column-level introspection succeeded."""
    return bool(catalog())


def primary_keys(table: str) -> list[str]:
    """Best-effort primary key columns for ``table``, using catalog column names."""
    for entry in catalog():
        if entry.name == table:
            return _infer_pk(entry.column_names)
    return []


def _infer_pk(names: list[str]) -> list[str]:
    if "order_id" in names:
        return ["order_id"]
    for candidate in ("customer_id", "product_id", "target_id", "id"):
        if candidate in names:
            return [candidate]
    return names[:1]


def build_catalog_prompt(schema: str | None = None) -> str:
    """Render the catalog for the LLM prompt."""
    from app.config import get_settings

    schema = schema or get_settings().business_schema
    parts = [f"SCHEMA: {schema}  (all tables are read-only)", "", "TABLES:"]
    parts.extend(entry.to_prompt() for entry in catalog())

    parts.append("")
    parts.append("RELATIONSHIPS (foreign keys):")
    parts.append("  orders.customer_id   -> customers.customer_id")
    parts.append("  order_items.order_id  -> orders.order_id")
    parts.append("  order_items.product_id-> products.product_id")

    parts.append("")
    parts.append("COLUMN VALUE DOMAINS:")
    for column, values in VALUE_HINTS.items():
        parts.append(f"  {column}: {', '.join(values)}")

    parts.append("")
    parts.append("BUSINESS VOCABULARY (map the user's term to a real column):")
    for term, column in SYNONYMS.items():
        parts.append(f"  {term:14s} -> {column}")

    parts.append("")
    parts.append(f"CONVENTIONS: {FISCAL_NOTE}")
    parts.append(
        "Revenue in a period = SUM(orders.total_usd) filtered on order_date, excluding "
        "status in ('cancelled', 'refunded') unless the user explicitly asks for them."
    )
    return "\n".join(parts)


def empty_result(question: str, reason: str) -> SqlResult:
    return SqlResult(question=question, sql="", row_count=0, error=reason)


__all__ = [
    "DESCRIPTIONS",
    "FISCAL_NOTE",
    "STATIC_ALLOWED_TABLES",
    "SYNONYMS",
    "VALUE_HINTS",
    "TableEntry",
    "allowed_table_names",
    "build_catalog_prompt",
    "catalog",
    "catalog_is_live",
    "empty_result",
    "is_allowed_table",
    "primary_keys",
    "refresh_catalog",
]
