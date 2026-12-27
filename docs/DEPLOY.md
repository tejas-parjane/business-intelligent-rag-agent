# Deploying the live demo

Three pieces, deployed separately:

| Piece | Where | What it is |
| --- | --- | --- |
| Database | Neon (or any Postgres + pgvector) | vectors, chunks, business replica |
| API | Render / Koyeb / Fly / Cloud Run | FastAPI, talks to OpenRouter + the DB |
| Frontend | GitHub Pages | the static client in `web/` |

Pages can only serve static files, which is why the API lives elsewhere.

## 1. Database (Neon)

1. Create a project and copy the **pooled** connection string.
2. Make sure the `vector` extension is available (Neon ships pgvector).
3. Put the DSN in `DATABASE_URL`:

```
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@ep-xxx.region.aws.neon.tech/neondb?sslmode=require
```

Use the *pooled* host (`-pooler.`), not the direct one, on a free tier.

The API runs `sql/init_db.sql` on startup when it can reach the database, so
`make db-init` is optional in a hosted environment. The bootstrap also migrates
an existing `query_log.user` column to `user_name` (required on PostgreSQL 18,
where `USER` is reserved). Run `db-init` manually if you prefer to see failures
loudly:

```bash
python -m app db init
python -m app db seed     # simulated business replica
```

## 2. API

### Environment variables

Set these on the service (not in the repo):

```
ENVIRONMENT=prod
DATABASE_URL=postgresql+psycopg://...

# OpenRouter
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=sk-or-v1-...
LLM_MODEL=openai/gpt-4o-mini
SQL_LLM_MODEL=openai/gpt-4o-mini
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_API_KEY=sk-or-v1-...
EMBEDDING_MODEL=openai/text-embedding-3-small
EMBEDDING_DIM=1536

# Public exposure
DEMO_READ_ONLY=true
API_KEY=<a long random string>
CORS_ORIGINS=https://<your-user>.github.io
APP_URL=https://<your-user>.github.io
APP_TITLE=BI RAG Agent
```

`EMBEDDING_DIM` must match the model you index with. Changing it after
ingesting invalidates every existing vector.

### What `DEMO_READ_ONLY=true` does

Only the read surface is mounted: `/ask`, `/health`, `/health/live`,
`/sources`, `/traces`, `/traces/metrics`, `/traces/{trace_id}`. The ingest and
admin routers are never registered, so they answer `404` — they cannot be
reached with any token, which is stronger than relying on a secret being absent.

Note that `/traces` and `/traces/metrics` are part of that public surface: they
expose the questions visitors asked and how they were answered. That is fine for
a demo on non-sensitive data. If you deploy anything real, either drop
`routes_logs` from `app/api/router.py` or put it behind `require_api_key`.

### Startup guard

In `ENVIRONMENT=prod` the app refuses to boot if `API_KEY` is empty or
`CORS_ORIGINS` contains `*`. Both are checked in `Settings.require_safe_exposure()`.

### Rate limiting

`/ask` is limited by an in-memory sliding window (`ASK_RATE_LIMIT_PER_MINUTE`,
default 20) keyed on the first `X-Forwarded-For` value. Two caveats:

- The counter is per process and resets on restart, so run **one instance**.
- It trusts `X-Forwarded-For`. Ensure your platform overwrites that header
  rather than appending to it, or clients can spoof their IP.

For anything beyond a demo, use platform-level rate limiting.

### Render (concrete steps)

1. New → Web Service → connect the repo.
2. Build command: `pip install -r requirements.txt -e .`
3. Start command: `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Add the environment variables above.
5. Health check path: `/api/v1/health/live` (liveness, does not require the DB).

Free instances sleep when idle, so the first request after a quiet period takes
several seconds. The client shows a "waking the server" hint, and
`DB_CONNECT_TIMEOUT_SECONDS` keeps a paused database from stalling a request for
minutes.

## 3. Frontend (GitHub Pages)

1. Push `web/` to the default branch. `.github/workflows/pages.yml` publishes
   it automatically.
2. In the repo settings: **Pages → Source → GitHub Actions**.
3. Set the API URL. Either edit `web/config.js` and push, or let each visitor
   override it:
   - via the "Connection settings" panel (stored in the browser), or
   - via a query string: `https://<user>.github.io/<repo>/?api=https://my-api.onrender.com`
4. The API's `CORS_ORIGINS` must contain the exact Pages origin.

The client has no build step and no bundler, so `web/` is published as-is.
There is no API key in the browser: a read-only demo does not need one, and any
write-capable key committed to a public repo should be considered compromised.

## Verifying a deployment

```bash
BASE=https://your-api.onrender.com

# Liveness - should not depend on the database
curl -s $BASE/api/v1/health/live

# Readiness - 200 when usable, 503 when the database is unreachable
curl -si $BASE/api/v1/health | head -1

# Read-only check: ingest and admin must be absent
curl -s $BASE/openapi.json | grep -c '"/api/v1/ingest'   # expect 0

# A real question
curl -s -X POST $BASE/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which EMEA customers have the highest refund rate?"}'
```

Then open the Pages URL and confirm the status pill turns green and a question
returns citations.

## Troubleshooting

**Client shows "Cannot reach the API"** — the origin is not in `CORS_ORIGINS`,
or the value is malformed. Comma lists and JSON arrays are both accepted;
`https://a.github.io,https://b.github.io` is fine. A wildcard is rejected in
production on purpose.

**`SettingsError: error parsing value for field "cors_origins"`** — should no
longer happen; the field is annotated `NoDecode` so `pydantic-settings` does not
try to JSON-parse it. If you see this, you are running an older commit.

**`/ask` returns 503 with "backend unhealthy"** — the API is up but cannot reach
Neon. Check `DB_CONNECT_TIMEOUT_SECONDS` and that the DSN includes
`sslmode=require`.

**Blank page on Pages** — the workflow runs `node --check web/app.js` before
publishing, so check the Actions log. Also confirm `web/.nojekyll` is committed,
otherwise Jekyll can drop the files.
