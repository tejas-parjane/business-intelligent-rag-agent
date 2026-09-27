"""Operator CLI.

Every operational task the service performs is reachable here as well as over
HTTP, so a deployment can be bootstrapped and smoke-tested without curl:

    bi-rag db init          apply schema + seed data
    bi-rag db seed          reload the business replica fixtures
    bi-rag ingest docs      ingest a document directory
    bi-rag ingest tables    vectorize business table rows
    bi-rag ask "..."        one-off question with citations
    bi-rag eval             run the golden set
    bi-rag stats            corpus + telemetry summary
    bi-rag serve            run the API
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from app.config import get_settings

app = typer.Typer(
    name="bi-rag",
    help="Business Intelligence RAG agent: ingest, query, evaluate, operate.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Schema and fixture management.", no_args_is_help=True)
ingest_app = typer.Typer(help="Corpus ingestion.", no_args_is_help=True)
ops_app = typer.Typer(help="Maintenance operations.", no_args_is_help=True)

app.add_typer(db_app, name="db")
app.add_typer(ingest_app, name="ingest")
app.add_typer(ops_app, name="ops")

console = Console()


def _fail(message: str) -> None:
    console.print(f"[bold red]error:[/] {message}")
    raise typer.Exit(code=1)


def _echo_payload(payload: Any) -> None:
    console.print_json(json.dumps(payload, default=str))


# --------------------------------------------------------------------------- #
# db
# --------------------------------------------------------------------------- #
@db_app.command("init")
def db_init() -> None:
    """Create schemas, tables, indexes and the pgvector extension."""
    from app.db.engine import run_init_sql

    try:
        run_init_sql()
    except Exception as exc:
        _fail(f"schema init failed: {type(exc).__name__}: {exc}")
        return
    settings = get_settings()
    console.print(
        f"[green]schema ready[/] (business={settings.business_schema}, rag={settings.rag_schema})"
    )


@db_app.command("seed")
def db_seed(force: bool = typer.Option(False, help="Reload fixtures even if rows exist.")) -> None:
    """Load the simulated business replica fixture data."""
    from app.config import get_settings as _settings
    from app.db.engine import get_sync_engine, run_init_sql, split_sql_statements

    settings = _settings()
    run_init_sql()

    seed_path = Path(__file__).resolve().parents[1] / "sql" / "seed_business.sql"
    if not seed_path.exists():
        _fail(f"seed file not found: {seed_path}")
        return

    sql = (
        seed_path.read_text(encoding="utf-8")
        .replace("{{BUSINESS_SCHEMA}}", settings.business_schema)
        .replace("{{RAG_SCHEMA}}", settings.rag_schema)
    )
    try:
        with get_sync_engine().begin() as conn:
            for statement in split_sql_statements(sql):
                conn.exec_driver_sql(statement)
    except Exception as exc:
        _fail(f"seed failed: {type(exc).__name__}: {exc}")
        return

    _ = force
    console.print(f"[green]seeded business replica[/] schema={settings.business_schema}")


@db_app.command("check")
def db_check() -> None:
    """Verify database connectivity and the pgvector extension."""
    from sqlalchemy import text as sa_text

    from app.db.engine import check_connection, get_sync_engine

    settings = get_settings()
    ok, detail = check_connection(settings)
    console.print(f"dsn:      {settings.masked_dsn()}")
    console.print(f"connect:  {'[green]ok[/]' if ok else '[red]failed[/]'} ({detail})")
    if not ok:
        raise typer.Exit(code=1)

    with get_sync_engine().connect() as conn:
        version = conn.execute(
            sa_text("SELECT extversion FROM pg_extension WHERE extname='vector'")
        ).scalar()
        pg_version = conn.execute(sa_text("SHOW server_version")).scalar()
    console.print(f"postgres: {pg_version}")
    console.print(f"pgvector: {version or '[red]not installed[/]'}")
    if not version:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #
@ingest_app.command("docs")
def ingest_docs(
    path: Path = typer.Argument(..., help="File or directory to ingest."),
    force: bool = typer.Option(False, help="Re-embed even when the content hash is unchanged."),
    recursive: bool = typer.Option(True, help="Recurse into subdirectories."),
) -> None:
    """Ingest documents from a file or directory into the vector store."""
    from app.db.engine import dispose_sync_engine
    from app.db.vector import reset_store_cache
    from app.ingest.pipeline import ingest_path

    if not path.exists():
        _fail(f"path not found: {path}")
        return

    async def run() -> None:
        table = Table(title="Ingestion")
        table.add_column("source")
        table.add_column("status")
        table.add_column("chunks", justify="right")
        table.add_column("ms", justify="right")
        table.add_column("note")

        def render(report: Any) -> None:
            colour = {"ok": "green", "skipped": "yellow", "failed": "red"}[report.status]
            note = report.error or "; ".join(report.warnings) or ""
            table.add_row(
                report.source_uri,
                f"[{colour}]{report.status}[/]",
                str(report.chunks_written),
                str(report.duration_ms),
                note[:70],
            )

        reports = await ingest_path(path, force=force, recursive=recursive, on_report=render)
        reset_store_cache()
        dispose_sync_engine()

        console.print(table)
        failed = [r for r in reports if r.status == "failed"]
        skipped = [r for r in reports if r.status == "skipped"]
        total = sum(r.chunks_written for r in reports)
        console.print(
            f"[bold]{len(reports)} file(s)[/], [bold]{total} chunks written[/]"
            + (f", {len(skipped)} unchanged" if skipped else "")
            + (f", [red]{len(failed)} failed[/]" if failed else "")
        )
        if failed:
            for report in failed:
                console.print(f"  [red]x[/] {report.source_uri}: {report.error}")
            raise typer.Exit(code=1)

    asyncio.run(run())


@ingest_app.command("tables")
def ingest_tables(
    tables: list[str] = typer.Option(
        None, "--table", "-t", help="Table to vectorize. Repeatable. Defaults to all."
    ),
    limit: int = typer.Option(None, help="Cap rows per table."),
    force: bool = typer.Option(True, help="Rebuild even if already ingested."),
) -> None:
    """Vectorize business table rows so individual rows become citable."""
    from app.ingest.structured import TableError, ingest_table, list_tables

    selected = list(tables) if tables else list_tables()
    if not selected:
        _fail("no business tables found (is the database seeded?)")
        return

    async def run() -> None:
        table_ui = Table(title="Table ingestion")
        table_ui.add_column("table")
        table_ui.add_column("status")
        table_ui.add_column("rows", justify="right")
        table_ui.add_column("ms", justify="right")
        for name in selected:
            try:
                report = await ingest_table(name, limit=limit, force=force)
                colour = {"ok": "green", "skipped": "yellow", "failed": "red"}[report.status]
                table_ui.add_row(
                    name,
                    f"[{colour}]{report.status}[/]",
                    str(report.chunks_written),
                    str(report.duration_ms),
                )
            except TableError as exc:
                table_ui.add_row(name, "[red]failed[/]", "-", "-")
                console.print(f"[red]{name}:[/] {exc}")
        console.print(table_ui)

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# query
# --------------------------------------------------------------------------- #
@app.command("ask")
def ask_command(
    question: str = typer.Argument(..., help="The question to answer."),
    top_k: int = typer.Option(None, help="Passages to retrieve."),
    alpha: float = typer.Option(None, help="Hybrid weight: 1.0 vector, 0.0 keyword."),
    no_sql: bool = typer.Option(False, "--no-sql", help="Forbid database access."),
    json_out: bool = typer.Option(False, "--json", help="Emit the full response as JSON."),
) -> None:
    """Answer a question with citations, against the live index."""
    from app.agent.graph import AgentContext, ask
    from app.obs.logging import configure_logging

    settings = get_settings()
    configure_logging("WARNING", "console")

    async def run() -> None:
        context = AgentContext(top_k=top_k, alpha=alpha, allow_sql=not no_sql)
        answer = await ask(question, context=context, settings=settings, persist=True)
        if json_out:
            _echo_payload(answer.model_dump(mode="json"))
            return

        console.print(f"\n[bold]{answer.answer}[/]\n")
        meta = (
            f"trace={answer.trace_id}  strategy={answer.strategy}  "
            f"confidence={answer.confidence:.2f}  grounded={answer.grounded}  "
            f"{answer.latency_ms}ms"
        )
        console.print(f"[dim]{meta}[/]\n")
        if answer.citations:
            cite_table = Table(title="Citations", show_lines=False)
            cite_table.add_column("id", style="bold")
            cite_table.add_column("source")
            cite_table.add_column("locator")
            cite_table.add_column("score", justify="right")
            for citation in answer.citations:
                locator = citation.source_uri
                if citation.page:
                    locator += f" p.{citation.page}"
                if citation.section:
                    locator += f" §{citation.section}"
                cite_table.add_row(
                    citation.citation_id,
                    citation.title or locator,
                    locator,
                    f"{citation.score:.4f}" if citation.score is not None else "-",
                )
            console.print(cite_table)
        if answer.sql_statements:
            console.print("\n[bold]SQL executed[/]")
            for statement in answer.sql_statements:
                console.print(f"  [dim]{statement}[/]")

    asyncio.run(run())


@app.command("search")
def search_command(
    query: str = typer.Argument(...),
    top_k: int = typer.Option(8),
    alpha: float = typer.Option(None),
) -> None:
    """Retrieve passages without calling the LLM. Useful for tuning chunking."""
    from app.retrieval.hybrid import retrieve

    async def run() -> None:
        chunks, trace = await retrieve(query, top_k=top_k, alpha=alpha)
        console.print(
            f"[dim]strategy={trace.strategy} counts={trace.counts} ms={trace.duration_ms}[/]\n"
        )
        table = Table(title=f"Results for: {query}")
        table.add_column("#", justify="right")
        table.add_column("score", justify="right")
        table.add_column("vec", justify="right")
        table.add_column("kw", justify="right")
        table.add_column("source")
        table.add_column("text")
        for index, chunk in enumerate(chunks, 1):
            table.add_row(
                str(index),
                f"{chunk.score:.4f}",
                f"{chunk.vector_score:.3f}" if chunk.vector_score is not None else "-",
                f"{chunk.keyword_score:.3f}" if chunk.keyword_score is not None else "-",
                chunk.source_uri,
                chunk.text[:110].replace("\n", " ") + ("…" if len(chunk.text) > 110 else ""),
            )
        console.print(table)

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@app.command("eval")
def eval_command(
    dataset: Path = typer.Option(None, help="Golden set path. Defaults to EVAL_DATASET."),
    llm: bool = typer.Option(False, "--llm", help="Also run LLM-judged faithfulness/relevance."),
    limit: int = typer.Option(None, help="Evaluate only the first N cases."),
    concurrency: int = typer.Option(4),
    out: Path = typer.Option(None, help="Write the JSON report here."),
) -> None:
    """Evaluate retrieval and generation quality against a golden set."""
    from app.eval.runner import run_evaluation
    from app.obs.logging import configure_logging

    configure_logging("WARNING", "console")

    async def run() -> None:
        report = await run_evaluation(
            str(dataset) if dataset else None,
            with_llm=llm,
            concurrency=concurrency,
            limit=limit,
            persist_output=out is None,
        )
        for line in report.summary_lines():
            console.print(line)

        if report.errors:
            console.print("\n[bold red]Failures[/]")
            for error in report.errors[:25]:
                console.print(f"  [red]x[/] {error}")
            if len(report.errors) > 25:
                console.print(f"  ... and {len(report.errors) - 25} more")

        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report.to_json(), encoding="utf-8")
            console.print(f"\n[green]report written to[/] {out}")

        if not report.passed:
            raise typer.Exit(code=1)

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# ops
# --------------------------------------------------------------------------- #
@app.command("stats")
def stats_command() -> None:
    """Corpus statistics and recent query telemetry."""
    from app.ingest.pipeline import corpus_stats
    from app.obs.traces import aggregate_metrics

    _echo_payload({"corpus": corpus_stats(), "metrics": aggregate_metrics(days=7)})


@ops_app.command("traces")
def traces_command(
    limit: int = typer.Option(20),
    trace_id: str = typer.Option(None, help="Show the full trace for one id."),
) -> None:
    """Inspect recent queries, or one full retrieval trace."""
    from app.obs.traces import get_trace, recent_logs

    if trace_id:
        trace = get_trace(trace_id)
        if trace is None:
            _fail(f"no trace found for '{trace_id}'")
            return
        _echo_payload(trace)
        return

    rows = recent_logs(limit=limit)
    if not rows:
        console.print("[dim]no queries logged yet[/]")
        return

    table = Table(title=f"Last {len(rows)} queries")
    table.add_column("trace_id", style="dim")
    table.add_column("strategy")
    table.add_column("gnd", justify="center")
    table.add_column("sql", justify="center")
    table.add_column("ms", justify="right")
    table.add_column("question")
    for row in rows:
        table.add_row(
            row["trace_id"][:10],
            str(row["strategy"]),
            "y" if row["grounded"] else "n",
            "y" if row["used_sql"] else "n",
            str(row["latency_ms"]),
            str(row["question"])[:60],
        )
    console.print(table)


@ops_app.command("validate-sql")
def validate_sql_command(sql: str = typer.Argument(...)) -> None:
    """Run a statement through the SQL safety guard and explain the verdict."""
    from app.sql.guard import validate_sql

    report = validate_sql(sql)
    colour = "green" if report.ok else "red"
    verdict = "ALLOWED" if report.ok else "BLOCKED"
    console.print(f"[bold {colour}]{verdict}[/]")
    if report.reason:
        console.print(f"reason: {report.reason}")
    if report.tables:
        console.print(f"tables: {', '.join(report.tables)}")


@ops_app.command("reset")
def reset_command(
    confirm: bool = typer.Option(False, "--yes", "-y", help="Required."),
) -> None:
    """Delete all documents, embeddings and query logs."""
    from app.db.engine import dispose_engine, dispose_sync_engine, truncate_all
    from app.db.vector import reset_store_cache

    if not confirm:
        _fail("refusing to reset without --yes. This deletes the entire ingested corpus.")
        return
    truncate_all()
    reset_store_cache()
    dispose_sync_engine()
    dispose_engine()
    console.print("[green]all RAG state deleted[/]")


@app.command("serve")
def serve_command(
    host: str = typer.Option("0.0.0.0"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False),
) -> None:
    """Run the FastAPI server."""
    import uvicorn

    uvicorn.run("app.main:app", host=host, port=port, reload=reload)


def main() -> None:
    """Entry point for the ``bi-rag`` console script."""
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted[/]")
        sys.exit(130)


if __name__ == "__main__":
    main()
