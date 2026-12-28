# BI RAG Agent

A retrieval-augmented Business Intelligence agent that answers questions over **both**
unstructured documents and a structured business replica, and cites its evidence.

**Live demo:** [business-intelligent-rag-agent.vercel.app](https://business-intelligent-rag-agent.vercel.app/) (Vercel + Neon, read-only) · [API docs](https://business-intelligent-rag-agent.vercel.app/docs)

- **Documents** (`.md`, `.txt`, `.pdf`, `.html`, `.csv`, `.docx`) are chunked, embedded
  and stored in PostgreSQL + pgvector alongside provenance.
- **Business tables** are described into a catalog, queried with a guarded text-to-SQL
  path, and can also be vectorized row-by-row so individual rows become citable.
- **Hybrid retrieval** blends vector similarity with keyword search (weighted RRF) and
  optional cross-encoder reranking, so exact identifiers and paraphrases both retrieve.
- **Every claim is cited.** Answers are grounded against retrieved evidence and the
  agent refuses rather than inventing numbers.
- **Every query is traced.** Candidate chunks, scores, latency and token usage are
  persisted so a recall regression is diagnosable after the fact.

## Hosting

`main` is the only branch and matches this README. Two supported deployments:

- **Vercel + Neon (single URL):** `web/` and the FastAPI ASGI app run together
  on Vercel, backed by Neon Postgres + pgvector. See [docs/VERCEL.md](docs/VERCEL.md).
- **Render / Koyeb / Fly + GitHub Pages:** a long-lived FastAPI service with
  the static `web/` client published by `.github/workflows/pages.yml`. See
  [docs/DEPLOY.md](docs/DEPLOY.md).

## Architecture

```
                 ┌──────────────┐
   question ────▶│  agent graph │  LangGraph: decide → retrieve → (SQL) → answer
                 └──────┬───────┘
                        │
        ┌───────────────┴────────────────┐
        ▼                                ▼
 ┌─────────────┐                 ┌──────────────┐
 │  hybrid     │                 │  text-to-SQL │  LLM → guard → execute
 │  retrieval  │                 └──────┬───────┘
 │ vector+BM25 │                        │ static allow-list guard
 │ + rerank    │                        ▼
 └──────┬──────┘                 business schema (read-only)
        │                            + sql:query log
        ▼
 ┌───────────────────────────────────────────┐
 │  PostgreSQL + pgvector                     │
 │  rag.chunk  (chunks, embedding, provenance)│
 │  rag.query_log / rag.retrieval_event       │
 └───────────────────────────────────────────┘
```

Two schemas are used deliberately:

- `business` — the simulated BI replica. Source of truth for SQL. Read-only to the agent.
- `rag` — provenance, ingest history and query telemetry owned by this application.

## Quickstart

```bash
cp .env.example .env          # then set OPENAI_API_KEY and POSTGRES_PASSWORD
make install-dev              # or: uv venv .venv && uv pip install -r requirements.txt -e .
make db-init                  # schemas, tables, indexes, pgvector extension
make db-seed                  # sample business replica
make ingest                   # embed data/docs
make ingest-tables            # vectorize business rows
make serve                    # http://127.0.0.1:8000/docs
```

Then:

```bash
make ask "Which EMEA customers have the highest refund rate?"    # or: python -m app ask "..."
make search "data pipeline certification"                        # retrieval only, no LLM
make eval                                                         # golden-set quality report
```

Requires Python 3.11+, PostgreSQL with pgvector, and an OpenAI (or OpenAI-compatible)
API key.

## CLI

All commands are also available as `python -m app <group> <command>`.

| Group | Commands |
| --- | --- |
| `db` | `init` (schema + extension), `seed` (fixtures), `check` (connectivity) |
| `ingest` | `docs <path>` (file or directory), `tables` (row-level vectorization) |
| `ask` | Answer a question with citations against the live index |
| `search` | Retrieve passages without calling the LLM; useful for tuning chunking |
| `eval` | Retrieval + generation quality against `evals/golden_set.yaml` |
| `stats` | Corpus statistics and recent query telemetry |
| `ops` | `traces`, `validate-sql`, `reset` |
| `serve` | Run the FastAPI server |

Run `python -m app <group> --help` for the full option list.

## HTTP API

All routes are under `/api/v1`. Interactive docs at `/docs`, schema at `/openapi.json`.

20 operations across 18 paths in the default read-write mode:

| Area | Endpoints |
| --- | --- |
| Query | `POST /ask`, `GET /sources` |
| Ingest | `POST /ingest/documents`, `POST /ingest/upload`, `POST /ingest/text`, `DELETE /ingest/documents` |
| Tables | `GET /ingest/tables`, `POST /ingest/tables`, `POST /ingest/tables/preview` |
| Admin | `GET /admin/stats`, `GET /admin/catalog/{table}`, `POST /admin/sql/validate` |
| Maintenance | `POST /admin/maintenance/init-db`, `…/purge-logs`, `…/reset` |
| Observability | `GET /traces`, `GET /traces/{trace_id}`, `GET /traces/metrics` |
| Health | `GET /health`, `GET /health/live` |

With `DEMO_READ_ONLY=true` only 7 of those remain (`/ask`, `/health`,
`/health/live`, `/sources`, `/traces`, `/traces/metrics`, `/traces/{trace_id}`);
the ingest and admin routers are never registered, so they `404` rather than
merely needing a token. See [docs/DEPLOY.md](docs/DEPLOY.md) for a public
deployment.

Every mutating endpoint requires `X-API-Key` when `API_KEY` is set, and `/ask`
is rate limited per client IP. In `ENVIRONMENT=prod` the app refuses to start
without `API_KEY` or with a wildcard `CORS_ORIGINS`.

`/health` returns `503` when the database is unreachable, so orchestrators can act on it.
Its body carries short stable verdicts, never raw driver exceptions — full details go to
the server log. Results are memoised for `HEALTH_CHECK_CACHE_SECONDS` (default 5) so a
down database cannot be re-probed on every request.

## SQL safety

Generated SQL is never executed directly. `app/sql/guard.py` enforces, in order:

1. A single statement starting with `SELECT` or `WITH` — no multi-statement injection.
2. No forbidden keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `GRANT`, `COPY`, …).
3. No forbidden functions (`pg_read_file`, `dblink`, `pg_sleep`, …).
4. Every referenced table resolves to the static allow-list of catalogued business tables.
5. Schema qualification matches the configured business schema; no cross-schema reads.
6. A positive, bounded `LIMIT`; results are truncated again at the executor.
7. Read-only, statement-timeout-bounded execution.

Blocked statements are reported with a reason. Exercise the guard directly:

```bash
python -m app ops validate-sql "SELECT * FROM business.orders; DROP TABLE orders"
```

## Configuration

All settings are environment-driven with validation — see `.env.example` for the full
list. Frequently tuned values:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | Chunking size and overlap |
| `RETRIEVAL_ALPHA` | `0.65` | `1.0` = pure vector, `0.0` = pure keyword |
| `RETRIEVAL_TOP_K` / `CANDIDATE_K` | `8` / `40` | Final vs. pre-rerank depth |
| `RERANK_ENABLED` | `true` | Cross-encoder reranking |
| `SQL_MAX_ROWS` / `SQL_TIMEOUT_SECONDS` | `200` / `15` | Guard and executor limits |
| `BUSINESS_SCHEMA` / `RAG_SCHEMA` | `business` / `rag` | Schema separation |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `json` | Structured vs. human-readable logs |
| `DB_CONNECT_TIMEOUT_SECONDS` | `5` | Bounds a stalled database connect |
| `HEALTH_CHECK_CACHE_SECONDS` | `5` | Memoises the `/health` probe |

`OPENAI_BASE_URL` points at any OpenAI-compatible endpoint, so OpenRouter works:

```bash
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=sk-or-v1-...
LLM_MODEL=openai/gpt-4o-mini
```

Embeddings can be routed independently via `EMBEDDING_BASE_URL` /
`EMBEDDING_API_KEY`. `APP_URL` and `APP_TITLE` populate the attribution headers
OpenRouter asks API apps to send. Keys are read from the server environment
only — never commit them or put them in `web/`.

## Evaluation

`evals/golden_set.yaml` holds 14 labelled cases across categories, each with a reference
answer, expected citations and category-specific thresholds. `make eval` reports:

- **Retrieval** — hit rate and MRR against the labelled source documents.
- **Generation** — citation precision/recall, faithfulness and refusal behaviour.
- **Per-category breakdown** plus threshold pass/fail, suitable as a regression gate.

`make eval LLM=1` additionally runs LLM-judged faithfulness and relevance (costs tokens).

Trace recall independently of the LLM. Widen `--top-k` and vary `--alpha` to see how the
hybrid balance changes what surfaces:

```bash
python -m app search "onboarding" --top-k 20
python -m app search "onboarding" --alpha 0.0   # pure keyword
python -m app search "onboarding" --alpha 1.0   # pure vector
```

## Development

```bash
make check          # lint + typecheck + tests
make lint           # ruff check
make fmt            # ruff check --fix + ruff format
make typecheck      # mypy app
make test           # pytest
```

The suite runs fully offline: no database, no API key, no network. Two safety
nets in `tests/conftest.py` enforce that — `OPENAI_API_KEY` is overwritten with
a fake value so a real key in your shell can never be used, and an autouse
fixture raises on any non-loopback socket connection, so a test that reached for
the network fails instead of quietly spending tokens.

Tests marked `integration` are skipped unless you opt in by setting
`BI_RAG_TEST_DATABASE=1` and pointing `.env` at a seeded database. Note that the
egress guard also blocks non-loopback traffic, so those tests additionally need
the guard relaxed — they are for local runs, not CI.

`tests/test_live_server_smoke.py` boots a real `uvicorn` subprocess and makes
real HTTP requests, so a startup regression or a CORS misconfiguration fails
loudly instead of only appearing once deployed.

`tests/test_frontend_contract.py` guards the contract between the API and the
static client in `web/`: renamed response fields, a lost citation field, or a
wildcard CORS default will fail the suite rather than render `undefined` in
public.

`typecheck` covers `app/`. The tests are not type-checked; extending that to
`tests/` needs the existing looseness cleaned up first.

On Windows the `Makefile` recipes need a POSIX shell — run them from Git Bash or WSL, or
invoke the commands directly:

```bash
.venv\Scripts\python.exe -m ruff check app tests
.venv\Scripts\python.exe -m mypy app
.venv\Scripts\python.exe -m pytest
```

## Docker

```bash
docker compose up -d          # PostgreSQL/pgvector + API (+ optional one-shot workers)
docker compose run --rm api python -m app db init
docker compose run --rm api python -m app db seed
```

## Troubleshooting

**`PermissionError` from pytest on Windows.** Some locked-down machines expose a
non-writable default temp directory. Point pytest at a writable one:

```bash
python -m pytest --basetemp="$TEMP/opencode/pytest-base"
```

**`/health` returns `503` and the log says `password authentication failed`.** The
credentials in `POSTGRES_USER` / `POSTGRES_PASSWORD` do not match the running server.
`DATABASE_URL`, if set, overrides the discrete `POSTGRES_*` values.

**Answers refuse frequently.** Retrieval is probably missing the evidence. Run
`python -m app search "<question>" --top-k 20` to inspect what was retrieved and its
scores before blaming the prompt, then tune `CHUNK_SIZE`, `RETRIEVAL_ALPHA` and
`RETRIEVAL_CANDIDATE_K`.

**The public demo hangs on a cold instance.** A paused free-tier database used to
block requests until the OS TCP timeout fired. That is now bounded by
`DB_CONNECT_TIMEOUT_SECONDS` (default 5) and the probe runs off the event loop.
If you still see it, confirm the deployed commit includes those settings.

**`SettingsError: error parsing value for field "cors_origins"`.** `pydantic-settings`
JSON-parses list-typed env vars unless the field is annotated `NoDecode`. The
field is annotated, so seeing this means you are running an older commit.

**`IngestReport` / model errors after editing `app/models/`.** Pydantic resolves
annotations lazily; after changing a type alias, restart the process.

## Frontend demo

`web/` is a dependency-free static client. `.github/workflows/pages.yml`
publishes it to GitHub Pages as-is; on Vercel, `scripts/vercel_build.py` copies
it into `public/` so the CDN serves it alongside the API.

On Vercel the client and API share one origin, so `apiBase` defaults to
`window.location.origin`. For a separate API (GitHub Pages or local dev),
override it in the "Connection settings" panel or with an `?api=` query string.
It is a small BI workspace rather than a plain chat box:

- **Ask Workspace:** retrieval presets (Auto Agent, Documents, Business Tables,
  Vector Only, Keyword Only) over `source_kinds`, `allow_sql`, `alpha` and `top_k`,
  with categorized example questions covering SQL, policy docs, cross-source
  synthesis and guardrail refusals.
- **Answer / SQL & Data / Retrieval Trace tabs:** rendered Markdown with clickable
  `[Cn]` citation chips linked to evidence cards, executed SQL with result tables
  and bar charts (from `debug.sql_results` when `include_debug=true`), and live
  per-candidate retrieval scores from `/api/v1/traces/{trace_id}`. Reports export
  as Markdown.
- **Analytics & Traces view:** live grounded/refusal/SQL rates, latency and strategy
  mix from `/api/v1/traces/metrics`, plus a clickable query log and trace inspector.

It still handles the states a public deployment actually hits: rate limiting,
an unhealthy database, and a sleeping free-tier host.

```bash
python -m app serve      # API on :8000, docs at /docs
```

To try the client locally, open `web/index.html?api=http://localhost:8000`
while `python -m app serve` is running. Deployment steps are in
[docs/VERCEL.md](docs/VERCEL.md) and [docs/DEPLOY.md](docs/DEPLOY.md).

No API key is needed in the browser for a read-only demo, and none should be
committed: `web/config.js` ships to a public URL.

## Layout

```
app/
  config.py            validated settings, DSN construction
  models/              domain and HTTP schemas
  db/                  engines, ORM models, pgvector helpers
  ingest/              loaders, metadata, chunking, pipelines
  retrieval/           hybrid search and reranking
  sql/                 catalog, guard, executor, generator
  agent/               graph, tools, citations
  obs/                 logging and query traces
  eval/                dataset, metrics, runner
  api/                 FastAPI routes
  cli.py               Typer CLI
web/                   static BI workspace client (Vercel + GitHub Pages)
docs/DEPLOY.md         live demo deployment
sql/                   schema bootstrap and fixtures
evals/golden_set.yaml  labelled evaluation cases
data/docs/             sample corpus
tests/                 offline test suite
```
