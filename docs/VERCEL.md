# Deploying to Vercel (all-in-one demo)

Vercel can host both pieces of this project behind **one URL**:

| Piece | Where | What it is |
| --- | --- | --- |
| Database | Neon (or any Postgres + pgvector) | vectors, chunks, business replica, query traces |
| Frontend + API | Vercel | `web/` served from `public/` by the CDN; FastAPI in `app/main.py` as a Python ASGI function |
| LLM / embeddings | OpenRouter (or OpenAI) | server-side keys only, via Vercel environment variables |

Static files (anything in `public/`) are served from the CDN; every other path
(`/api/v1/*`, `/docs`, `/openapi.json`, `/health`) reaches FastAPI. The build step
`scripts/vercel_build.py` copies `web/` into `public/`, so `web/` stays the single
source of truth shared with GitHub Pages.

## 1. Prepare the database (once)

1. Create a Neon project with the `vector` extension available, and copy the
   **pooled** (`-pooler.`) connection string with `?sslmode=require`.
2. From a local checkout pointing at that database, seed it once:

   ```bash
   export DATABASE_URL="postgresql+psycopg://USER:PASS@ep-xxx-pooler.region.aws.neon.tech/neondb?sslmode=require"
   bi-rag db init
   bi-rag db seed
   bi-rag ingest docs data/docs
   bi-rag ingest tables
   ```

   `sql/init_db.sql` creates both schemas and migrates a legacy `query_log.user`
   column to `user_name`. If your Neon role cannot create extensions, run
   `CREATE EXTENSION IF NOT EXISTS vector;` in the Neon SQL editor first.

## 2. Import the repository into Vercel

1. In Vercel, **Add New → Project** and import
   `tejas-parjane/business-intelligent-rag-agent`.
2. Keep the root directory at `.`. Vercel detects FastAPI from
   `requirements.txt`/`pyproject.toml` and uses `[tool.vercel] entrypoint =
   "app.main:app"` from `pyproject.toml`; the build script in the same section
   populates `public/` from `web/`.
3. `vercel.json` sets `maxDuration: 60` for `app/main.py` and excludes tests,
   docs, caches and fixtures from the function bundle.
4. Add the environment variables below, then **Deploy**.

### Environment variables

```text
ENVIRONMENT=prod
DEMO_READ_ONLY=true
DATABASE_URL=postgresql+psycopg://USER:PASS@ep-xxx-pooler.region.aws.neon.tech/neondb?sslmode=require
SKIP_DB_BOOTSTRAP=true
SERVE_WEB_UI=true

OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=sk-or-v1-...
LLM_MODEL=openai/gpt-4o-mini
SQL_LLM_MODEL=openai/gpt-4o-mini
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_API_KEY=sk-or-v1-...
EMBEDDING_MODEL=openai/text-embedding-3-small
EMBEDDING_DIM=1536

CORS_ORIGINS=https://<your-project>.vercel.app
APP_URL=https://<your-project>.vercel.app
APP_TITLE=BI RAG Agent

POSTGRES_POOL_MIN=1
POSTGRES_POOL_MAX=3
DB_CONNECT_TIMEOUT_SECONDS=5
ASK_RATE_LIMIT_PER_MINUTE=5
```

Why the serverless-specific values matter:

- **`SKIP_DB_BOOTSTRAP=true`** — the ASGI lifespan runs on every cold start.
  Skipping the startup connectivity probe and `run_init_sql()` avoids re-applying
  the schema on each instance; you already seeded the database in step 1.
- **`SERVE_WEB_UI=true`** — mounts `web/` inside FastAPI as a fallback, so `/`,
  `/index.html`, `/app.js`, `/styles.css` and `/config.js` work even if the
  `public/` CDN build step was skipped or overridden in the Vercel dashboard.
- **`POSTGRES_POOL_MAX=3`** — each serverless instance holds its own cached
  connection pools. Keep them small so a busy demo stays under Neon's free-tier
  connection limit. Always use the pooled `-pooler.` host.
- **`DEMO_READ_ONLY=true`** — ingest and admin routers are never registered, so
  write endpoints return `404` and visitors cannot drive your paid LLM key.
  `ENVIRONMENT=prod` also refuses to boot on a wildcard `CORS_ORIGINS`.
- **`ASK_RATE_LIMIT_PER_MINUTE=5`** — the limiter is in-memory and per-instance,
  so set it low and rely on Vercel's platform/WAF limits for real abuse control.

`EMBEDDING_DIM` must match the model you indexed with (1536 for
`openai/text-embedding-3-small`); changing it after ingestion invalidates every
vector.

## 3. Verify

```bash
BASE=https://<your-project>.vercel.app

curl -s $BASE/ | head -c 120                       # static client HTML
curl -s $BASE/api/v1/health/live                   # liveness, no DB needed
curl -si $BASE/api/v1/health | head -1             # 200 when DB is reachable
curl -s $BASE/openapi.json | grep -c '"/api/v1/ingest'   # expect 0
curl -s -X POST $BASE/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which EMEA customers have the highest refund rate?"}'
```

Open the deployment URL: the status pill should turn green and a question should
return an answer with citations. Interactive API docs are at `/docs`.

## Serverless caveats

- **Cold starts:** importing FastAPI/LangChain and creating pools takes a couple
  of seconds on the first request after an idle period. Fluid compute keeps
  warm instances between requests; a Neon free database can also pause, which
  `DB_CONNECT_TIMEOUT_SECONDS=5` bounds.
- **In-memory state:** `/ask` rate limiting and `/health` caching are per
  instance. Fine for a portfolio demo; use a shared store (e.g. Upstash Redis)
  or platform rate limiting if you expect real traffic.
- **Limits:** 60s function duration (`vercel.json`), 4.5 MB request/response
  bodies, 500 MB uncompressed Python bundle. The app's `/ask` responses are
  small and its dependencies contain no ML model weights, so all three fit.
- **Plan:** Vercel Hobby is for personal, non-commercial projects. Check the
  current Active CPU and invocation allowances before sharing widely.
- **Public traces:** `/api/v1/traces` and `/api/v1/traces/metrics` are part of
  the read-only surface. They are safe with seeded synthetic data; remove
  `routes_logs` from `app/api/router.py` for any real user data.
- **Local dev:** `apiBase` in `web/config.js` is `window.location.origin`, so
  running the client alongside `python -m app serve` needs `?api=http://localhost:8000`
  or an entry in the "Connection settings" panel.

## Alternative

If you prefer a long-lived Python process (no cold starts, reliable in-memory
rate limiting), deploy FastAPI on Render/Fly with Neon and use Vercel or GitHub
Pages only for `web/` — see [docs/DEPLOY.md](DEPLOY.md).
