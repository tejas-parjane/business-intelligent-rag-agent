"""SQL safety guard.

LLM-generated SQL is untrusted input. This module is the enforcement point: the
generator's output passes through :func:`validate_sql` before it can reach a
connection, and the executor additionally opens in a read-only transaction.

The guard is deliberately conservative. It rejects on ambiguity rather than
trying to prove safety, because a false negative costs a failed query while a
false positive costs a data breach. Validation runs on *parsed structure*
(sqlparse) rather than regex alone, so comments, string literals and dollar
quoting cannot be used to smuggle a second statement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlparse
from sqlparse import tokens as T

# Keywords that must never appear. ``WITH`` is deliberately absent: CTEs are
# read-only and are the correct tool for nested analytics.
FORBIDDEN_KEYWORDS = frozenset(
    {
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "create",
        "truncate",
        "grant",
        "revoke",
        "comment",
        "copy",
        "call",
        "do",
        "execute",
        "exec",
        "vacuum",
        "analyze",
        "reindex",
        "cluster",
        "lock",
        "set",
        "reset",
        "listen",
        "notify",
        "prepare",
        "deallocate",
        "refresh",
        "security",
        "import",
        "load",
    }
)

# Functions that can read files, run commands, or reach the network.
FORBIDDEN_FUNCTIONS = frozenset(
    {
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "pg_sleep",
        "pg_sleep_for",
        "dblink",
        "dblink_exec",
        "pg_try_advisory_lock",
        "pg_advisory_lock",
        "set_config",
        "pg_reload_conf",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_backup_start",
        "version",
        "current_setting",
        "inet_client_addr",
        "pg_client_encoding",
    }
)

# Schemas that must never be referenced, even read-only.
FORBIDDEN_SCHEMAS = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "pg_toast",
        "pg_temp",
        "catalog_history",
        "pgagent",
    }
)

# Only the business schema is readable.
ALLOWED_SCHEMA_PREFIX = "business"

# Matches a table reference in FROM/JOIN, with an optional alias, capturing the
# qualified name so the alias can be excluded from the schema scan below.
_TABLE_REF = re.compile(
    r"\b(?:from|join)\s+"
    r"(?P<quoted>\"[A-Za-z_][\w$]*\"|[A-Za-z_][\w$]*)"
    r"(?:\s*\.\s*(?P<quoted2>\"[A-Za-z_][\w$]*\"|[A-Za-z_][\w$]*))?"
    r"(?:\s+(?:as\s+)?(?P<alias>[A-Za-z_][\w$]*))?"
    r"(?=\s*(?:,|join|left|right|inner|outer|cross|full|on|where|group|order|limit|having|union|\)|$))",
    re.IGNORECASE | re.VERBOSE,
)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_LIMIT_RE = re.compile(r"\blimit\b", re.IGNORECASE)
# A LIMIT argument that is a positive integer literal, or a bind parameter
# (``:n`` / ``%(name)s``) whose value the guard cannot see. Anything else --
# ``LIMIT -5``, ``LIMIT ALL``, ``LIMIT (SELECT ...)`` -- is rejected, because
# PostgreSQL either errors on it or applies no cap at all.
_LIMIT_ARG = re.compile(
    r"\blimit\s+(?P<arg>\d+|:[\w$]+|%[\w$()]+s|@\w+)",
    re.IGNORECASE,
)
# `WITH [RECURSIVE] name [ (cols) ] AS [MATERIALIZED] (`, and the `, name AS (`
# that starts each subsequent CTE.
_CTE_NAME = re.compile(
    r"(?:\bwith\s+|,\s*)(?:recursive\s+)?"
    r"(?P<name>\"[A-Za-z_][\w$]*\"|[A-Za-z_][\w$]*)"
    r"\s*(?:\([^)]*\)\s*)?"
    r"as\s+(?:(?:not\s+)?materialized\s*)?\(",
    re.IGNORECASE,
)


class SqlRejected(ValueError):
    """Raised when generated SQL fails validation. The message is user-safe."""


@dataclass(slots=True)
class GuardReport:
    """Outcome of validating a statement."""

    ok: bool
    statements: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    reason: str | None = None

    def raise_for_status(self) -> None:
        if not self.ok:
            raise SqlRejected(self.reason or "SQL rejected by safety guard")


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out comments and string literals so keyword scanning cannot be fooled.

    Preserves character length and newlines, which keeps sqlparse's position
    tracking aligned with the original statement.
    """
    chars = list(sql)
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                chars[i] = " "
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth, i = 1, i + 2
            chars[i - 2] = chars[i - 1] = " "
            while i < n and depth:
                if sql.startswith("/*", i):
                    depth += 1
                    chars[i] = chars[i + 1] = " "
                    i += 2
                    continue
                if sql.startswith("*/", i):
                    depth -= 1
                    chars[i] = chars[i + 1] = " "
                    i += 2
                    continue
                if sql[i] != "\n":
                    chars[i] = " "
                i += 1
            continue
        if ch == "'":
            # E'' and U&'' prefixed literals.
            j = i - 1
            if j >= 0 and sql[j] in "eEuU&" and (j == 0 or not _IDENT.match(sql[j - 1])):
                chars[j] = " "
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        chars[i] = chars[i + 1] = " "
                        i += 2
                        continue
                    i += 1
                    break
                if sql[i] == "\\" and i > 0 and sql[i - 1] in "eE":
                    i += 2
                    continue
                if sql[i] != "\n":
                    chars[i] = " "
                i += 1
            continue
        if ch == "$":
            tag_end = sql.find("$", i + 1)
            if tag_end != -1 and all(c.isalnum() or c == "_" for c in sql[i + 1 : tag_end]):
                tag = sql[i : tag_end + 1]
                close = sql.find(tag, tag_end + 1)
                end = n if close == -1 else close + len(tag)
                for k in range(i, end):
                    if sql[k] != "\n":
                        chars[k] = " "
                i = end
                continue
        i += 1
    return "".join(chars)


def _split_statements(sql: str) -> list[str]:
    """Split on top-level semicolons using sqlparse (comment/string aware)."""
    statements = []
    for raw in sqlparse.parse(sql):
        text = str(raw).strip()
        if not text or text == ";":
            continue
        if not text.endswith(";"):
            text = f"{text};"
        statements.append(text)
    return statements


def _unquote(identifier: str) -> str:
    """Strip double quotes from a SQL identifier: ``"orders"`` -> ``orders``."""
    return identifier.strip('"').replace('""', '"')


def _cte_names(masked: str) -> set[str]:
    """Names introduced by a ``WITH`` clause, lowercased and unquoted.

    A CTE name is not a table, so ``SELECT * FROM recent`` where ``recent`` was
    defined as a CTE must not be checked against the table allow-list. Without
    this, every CTE the generator is told to use would be rejected.
    """
    return {_unquote(m.group("name")).lower() for m in _CTE_NAME.finditer(masked)}


def _table_references(masked: str) -> tuple[list[str], set[str]]:
    """Return (qualified table refs, defined table aliases) from a masked statement.

    Quoted identifiers are normalised, and aliases are collected so that
    ``orders.customer_id`` is not mistaken for a reference to a schema named
    ``orders``. References to CTE names are dropped: they resolve to the CTE
    body, which is itself already scanned for forbidden keywords.
    """
    ctes = _cte_names(masked)
    tables: list[str] = []
    aliases: set[str] = set()
    for match in _TABLE_REF.finditer(masked):
        first = _unquote(match.group("quoted"))
        second = match.group("quoted2")
        # The alias is recorded before the CTE check: `JOIN recent r ON r.x`
        # must register `r`, otherwise `r.x` in the ON clause looks like a
        # reference to a schema named `r`.
        alias = match.group("alias")
        if alias:
            aliases.add(alias.lower())
        if first.lower() in ctes:
            continue
        if second:
            tables.append(f"{first.lower()}.{_unquote(second).lower()}")
        else:
            tables.append(f"*.{first.lower()}")
    return tables, aliases


def _scan_identifiers(
    masked: str, aliases: set[str] | None = None
) -> tuple[set[str], set[str], set[str]]:
    """Return (keywords, function names, dotted schema references) in masked SQL.

    sqlparse supplies the token classification; a regex pass afterwards catches
    schema-qualified names and function calls that it tags as plain names.
    ``aliases`` (table aliases) are excluded from the schema set.
    """
    aliases = aliases or set()
    keywords: set[str] = set()
    functions: set[str] = set()
    schemas: set[str] = set()

    for statement in sqlparse.parse(masked):
        for token in statement.flatten():
            if token.ttype is T.Keyword:
                keywords.add(token.value.lower())
            elif token.ttype is T.Name.Builtin:
                functions.add(token.value.lower())

    for match in re.finditer(r"\b([A-Za-z_][\w$]*)\s*\(", masked):
        functions.add(match.group(1).lower())
    for match in re.finditer(r"\b\"?([A-Za-z_][\w$]*)\"?\s*\.\s*\"?[A-Za-z_][\w$]*\b", masked):
        name = match.group(1).lower()
        if name in aliases:
            continue
        schemas.add(name)

    return keywords, functions, schemas


def validate_sql(sql: str, *, require_limit: bool = True, max_rows: int = 200) -> GuardReport:
    """Validate LLM-generated SQL.

    Returns a :class:`GuardReport`; call ``raise_for_status()`` to turn a failure
    into an exception. Checks, in order:

    1. Non-empty and parseable.
    2. Exactly one statement.
    3. Starts with ``SELECT`` (or a ``WITH`` whose body is a SELECT).
    4. No forbidden keyword anywhere.
    5. No forbidden function anywhere.
    6. No reference to a non-allow-listed schema.
    7. Every referenced table is catalog-allow-listed.
    8. A ``LIMIT`` is present and within bounds.
    """
    if not sql or not sql.strip():
        return GuardReport(ok=False, reason="empty statement")

    masked = _strip_literals_and_comments(sql)
    # The mask is for *inspection* only. Splitting the original alongside it lets
    # every safety check run against the mask while still handing the caller the
    # real text: returning the masked copy would blank out string literals and
    # make the executed statement compare against spaces (e.g. status = '   ').
    masked_statements = _split_statements(masked)
    real_statements = _split_statements(sql)
    if not masked_statements:
        return GuardReport(ok=False, reason="no SQL statement found")
    if len(masked_statements) > 1:
        return GuardReport(ok=False, reason=f"expected 1 statement, got {len(masked_statements)}")
    if len(real_statements) != len(masked_statements):
        return GuardReport(ok=False, reason="could not align statement with its masked form")

    # Guard checks read the masked form...
    stripped = masked_statements[0].strip().rstrip(";").strip()
    # ...but the caller executes the original, literals intact.
    executable = real_statements[0].strip().rstrip(";").strip()
    if not stripped or not executable:
        return GuardReport(ok=False, reason="empty statement")

    head = re.match(r"(?is)^(?:select|with)\b", stripped)
    if not head:
        first_word = re.match(r"(?i)^(\w+)", stripped)
        word = first_word.group(1).upper() if first_word else "?"
        return GuardReport(ok=False, reason=f"only SELECT is permitted, got {word}")

    if head.group(0).lower() == "with":
        # The CTE body must be anchored on a SELECT, not an INSERT ... RETURNING.
        has_anchored_select = re.search(r"(?is)\)\s*select\b", stripped) or re.match(
            r"(?is)^with\b.*\bselect\b", stripped
        )
        if not has_anchored_select and not re.search(r"(?is)\bselect\b", stripped):
            return GuardReport(ok=False, reason="CTE does not contain a SELECT")

    # Table references are resolved first: the aliases they define are needed to
    # tell a real schema qualifier apart from `alias.column` in the SELECT list.
    tables, aliases = _table_references(stripped)
    keywords, functions, schemas = _scan_identifiers(stripped, aliases)

    bad_keywords = sorted(keywords & FORBIDDEN_KEYWORDS)
    if bad_keywords:
        return GuardReport(ok=False, reason=f"forbidden keyword(s): {', '.join(bad_keywords)}")

    bad_functions = sorted(functions & FORBIDDEN_FUNCTIONS)
    if bad_functions:
        return GuardReport(ok=False, reason=f"forbidden function(s): {', '.join(bad_functions)}")

    for schema in sorted(schemas):
        if schema in FORBIDDEN_SCHEMAS:
            return GuardReport(ok=False, reason=f"access to schema '{schema}' is not permitted")
        if schema not in {"business", ALLOWED_SCHEMA_PREFIX}:
            return GuardReport(ok=False, reason=f"schema '{schema}' is not allow-listed")

    from app.sql.catalog import allowed_table_names

    allow = allowed_table_names()
    cleaned_tables: list[str] = []
    for ref in tables:
        if ref.startswith("*."):
            name = ref[2:]
            if name not in allow:
                return GuardReport(ok=False, reason=f"table '{name}' is not allow-listed")
            cleaned_tables.append(f"business.{name}")
        else:
            if ref.split(".", 1)[1] not in allow:
                return GuardReport(ok=False, reason=f"table '{ref}' is not allow-listed")
            cleaned_tables.append(ref)

    if not cleaned_tables:
        return GuardReport(ok=False, reason="no table referenced")

    if require_limit:
        if not _LIMIT_RE.search(stripped):
            return GuardReport(ok=False, reason="statement must include a LIMIT")
        limit_arg = _LIMIT_ARG.search(stripped)
        if not limit_arg:
            return GuardReport(
                ok=False, reason="LIMIT must be a positive integer or a bind parameter"
            )
        arg = limit_arg.group("arg")
        if arg.isdigit() and int(arg) > max_rows:
            return GuardReport(ok=False, reason=f"LIMIT exceeds the maximum of {max_rows} rows")

    return GuardReport(ok=True, statements=[executable], tables=sorted(set(cleaned_tables)))


def enforce_limit(sql: str, max_rows: int) -> str:
    """Append/replace the final LIMIT so results can never exceed ``max_rows``.

    The guard allows a bind-parameter LIMIT in validated statements, so a purely
    numeric replacement would miss it and append a second LIMIT, producing
    invalid SQL. Replace any final LIMIT argument that is not a bounded integer
    literal instead. Literals and comments are masked only to *locate* the
    keyword; the returned statement keeps the original text intact.
    """
    stripped = sql.strip().rstrip(";").strip()
    masked = _strip_literals_and_comments(stripped)
    matches = list(re.finditer(r"(?i)\blimit\b", masked))
    if matches:
        last = matches[-1]
        arg = stripped[last.end() :].strip().rstrip(";").strip()
        if arg.isdigit() and int(arg) <= max_rows:
            return f"{stripped};"
        return f"{stripped[: last.start()].rstrip()} LIMIT {max_rows};"
    return f"{stripped} LIMIT {max_rows};"


__all__ = [
    "ALLOWED_SCHEMA_PREFIX",
    "FORBIDDEN_FUNCTIONS",
    "FORBIDDEN_KEYWORDS",
    "FORBIDDEN_SCHEMAS",
    "GuardReport",
    "SqlRejected",
    "_strip_literals_and_comments",
    "enforce_limit",
    "validate_sql",
]
