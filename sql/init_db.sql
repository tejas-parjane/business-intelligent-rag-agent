-- ===========================================================================
-- BI RAG Agent :: database bootstrap
--
-- Idempotent. Run on every container start and from `make db-init`.
-- Placeholders are substituted by app.db.engine.run_init_sql().
--
--   {{BUSINESS_SCHEMA}}  simulated read-only business replica (text-to-SQL)
--   {{RAG_SCHEMA}}       RAG provenance, telemetry and pgvector tables
-- ===========================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE SCHEMA IF NOT EXISTS {{BUSINESS_SCHEMA}};
CREATE SCHEMA IF NOT EXISTS {{RAG_SCHEMA}};

-- ---------------------------------------------------------------------------
-- Provenance + keyword search
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS {{RAG_SCHEMA}}.document (
    id                 varchar(64) PRIMARY KEY,
    source_uri         varchar(1024) NOT NULL UNIQUE,
    title              varchar(512) NOT NULL DEFAULT '',
    source_kind        varchar(32)  NOT NULL DEFAULT 'document',
    content_hash       varchar(64),
    metadata           jsonb        NOT NULL DEFAULT '{}'::jsonb,
    is_active          boolean      NOT NULL DEFAULT true,
    first_ingested_at  timestamptz  NOT NULL DEFAULT now(),
    last_ingested_at   timestamptz  NOT NULL DEFAULT now(),
    created_at         timestamptz  NOT NULL DEFAULT now(),
    updated_at         timestamptz  NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_document_source_kind ON {{RAG_SCHEMA}}.document (source_kind);

CREATE TABLE IF NOT EXISTS {{RAG_SCHEMA}}.chunk (
    id              varchar(64) PRIMARY KEY,
    document_id     varchar(64)  NOT NULL
                    REFERENCES {{RAG_SCHEMA}}.document (id) ON DELETE CASCADE,
    ordinal         integer      NOT NULL DEFAULT 0,
    text            text         NOT NULL,
    token_estimate  integer      NOT NULL DEFAULT 0,
    char_start      integer      NOT NULL DEFAULT 0,
    char_end        integer      NOT NULL DEFAULT 0,
    source_kind     varchar(32)  NOT NULL DEFAULT 'document',
    source_uri      varchar(1024) NOT NULL DEFAULT '',
    title           varchar(512) NOT NULL DEFAULT '',
    page            integer,
    section         varchar(512),
    row_locator     jsonb,
    metadata        jsonb        NOT NULL DEFAULT '{}'::jsonb,
    created_at      timestamptz  NOT NULL DEFAULT now(),
    -- Weighted full-text index. Title and section are boosted so that a hit on a
    -- heading outranks a hit buried in body prose.
    search_vector   tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', coalesce(title, '')),          'A') ||
                        setweight(to_tsvector('english', coalesce(section, '')),       'B') ||
                        setweight(to_tsvector('english', coalesce(text, '')),           'D')
                    ) STORED
);
CREATE INDEX IF NOT EXISTS ix_chunk_document_ordinal ON {{RAG_SCHEMA}}.chunk (document_id, ordinal);
CREATE INDEX IF NOT EXISTS ix_chunk_source_kind     ON {{RAG_SCHEMA}}.chunk (source_kind);
CREATE INDEX IF NOT EXISTS ix_chunk_search_vector   ON {{RAG_SCHEMA}}.chunk USING GIN (search_vector);
CREATE INDEX IF NOT EXISTS ix_chunk_text_trgm       ON {{RAG_SCHEMA}}.chunk USING GIN (text gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- Telemetry
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS {{RAG_SCHEMA}}.ingest_run (
    id              varchar(64) PRIMARY KEY,
    run_id          varchar(64)  NOT NULL,
    source_uri      varchar(1024),
    source_kind     varchar(32)  NOT NULL DEFAULT 'document',
    status          varchar(32)  NOT NULL DEFAULT 'ok',
    chunks_written  integer      NOT NULL DEFAULT 0,
    chunks_deleted  integer      NOT NULL DEFAULT 0,
    characters      integer      NOT NULL DEFAULT 0,
    embedding_model varchar(128),
    message         text,
    duration_ms     integer      NOT NULL DEFAULT 0,
    started_at      timestamptz  NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_ingest_run_started_at ON {{RAG_SCHEMA}}.ingest_run (started_at);

CREATE TABLE IF NOT EXISTS {{RAG_SCHEMA}}.query_log (
    id                serial PRIMARY KEY,
    trace_id          varchar(64)  NOT NULL UNIQUE,
    question          text          NOT NULL,
    strategy          varchar(32)   NOT NULL DEFAULT 'none',
    answer_preview    text          NOT NULL DEFAULT '',
    grounded          boolean       NOT NULL DEFAULT true,
    refusal           boolean       NOT NULL DEFAULT false,
    confidence        double precision NOT NULL DEFAULT 0,
    citation_count    integer       NOT NULL DEFAULT 0,
    used_sql          boolean       NOT NULL DEFAULT false,
    sql_statements    jsonb,
    retrieved_ids     jsonb,
    retrieved_scores  jsonb,
    latency_ms        integer       NOT NULL DEFAULT 0,
    llm_calls         integer       NOT NULL DEFAULT 0,
    prompt_tokens     integer       NOT NULL DEFAULT 0,
    completion_tokens integer       NOT NULL DEFAULT 0,
    model             varchar(128),
    -- Named user_name, not user: `USER` became a reserved word in PostgreSQL 18
    -- (Neon), where an unquoted `user` column fails to parse. The Python
    -- attribute is still `user`; the ORM maps it to this column.
    user_name         varchar(128),
    error             text,
    created_at        timestamptz  NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_query_log_created_at ON {{RAG_SCHEMA}}.query_log (created_at);
CREATE INDEX IF NOT EXISTS ix_query_log_strategy   ON {{RAG_SCHEMA}}.query_log (strategy);

-- Migrate pre-existing deployments whose query_log still has the old `user`
-- column (reserved in PostgreSQL 18). CREATE TABLE IF NOT EXISTS above is a
-- no-op for them, so rename in place. The DO block is idempotent: no-op when
-- the column is already `user_name`.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = '{{RAG_SCHEMA}}'
          AND table_name = 'query_log'
          AND column_name = 'user'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = '{{RAG_SCHEMA}}'
          AND table_name = 'query_log'
          AND column_name = 'user_name'
    ) THEN
        ALTER TABLE {{RAG_SCHEMA}}.query_log RENAME COLUMN "user" TO user_name;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS {{RAG_SCHEMA}}.retrieval_event (
    id            serial PRIMARY KEY,
    trace_id      varchar(64)   NOT NULL,
    rank          integer       NOT NULL DEFAULT 0,
    chunk_id      varchar(64)   NOT NULL,
    source_uri    varchar(1024) NOT NULL DEFAULT '',
    score         double precision NOT NULL DEFAULT 0,
    vector_score  double precision,
    keyword_score double precision,
    rerank_score  double precision,
    selected      boolean       NOT NULL DEFAULT false,
    created_at    timestamptz   NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_retrieval_event_trace_id ON {{RAG_SCHEMA}}.retrieval_event (trace_id);

-- ===========================================================================
-- Simulated business replica
--
-- Stands in for the warehouse tables a real deployment would expose read-only.
-- Every table here is whitelisted in app/sql/catalog.py.
-- ===========================================================================
CREATE TABLE IF NOT EXISTS {{BUSINESS_SCHEMA}}.customers (
    customer_id   integer PRIMARY KEY,
    customer_name varchar(200)  NOT NULL,
    segment       varchar(50)   NOT NULL,
    region        varchar(50)   NOT NULL,
    country       varchar(80)   NOT NULL,
    industry      varchar(100)  NOT NULL,
    arr_usd       numeric(14,2) NOT NULL,
    onboarded_on  date          NOT NULL,
    is_active     boolean       NOT NULL DEFAULT true
);

CREATE TABLE IF NOT EXISTS {{BUSINESS_SCHEMA}}.products (
    product_id   integer PRIMARY KEY,
    product_name varchar(200)  NOT NULL,
    category     varchar(100)  NOT NULL,
    unit_price   numeric(12,2) NOT NULL,
    cost_usd     numeric(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS {{BUSINESS_SCHEMA}}.orders (
    order_id      integer PRIMARY KEY,
    customer_id   integer       NOT NULL REFERENCES {{BUSINESS_SCHEMA}}.customers (customer_id),
    order_date    date          NOT NULL,
    status        varchar(30)   NOT NULL,
    channel       varchar(30)   NOT NULL,
    region        varchar(50)   NOT NULL,
    total_usd     numeric(14,2) NOT NULL,
    discount_pct  numeric(5,2)  NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS {{BUSINESS_SCHEMA}}.order_items (
    order_id    integer NOT NULL REFERENCES {{BUSINESS_SCHEMA}}.orders (order_id) ON DELETE CASCADE,
    product_id  integer NOT NULL REFERENCES {{BUSINESS_SCHEMA}}.products (product_id),
    quantity    integer NOT NULL,
    unit_price  numeric(12,2) NOT NULL,
    PRIMARY KEY (order_id, product_id)
);

CREATE TABLE IF NOT EXISTS {{BUSINESS_SCHEMA}}.sales_targets (
    target_id   integer PRIMARY KEY,
    region      varchar(50)  NOT NULL,
    quarter     varchar(10)  NOT NULL,
    fiscal_year integer      NOT NULL,
    target_usd  numeric(14,2) NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_orders_customer    ON {{BUSINESS_SCHEMA}}.orders (customer_id);
CREATE INDEX IF NOT EXISTS ix_orders_date        ON {{BUSINESS_SCHEMA}}.orders (order_date);
CREATE INDEX IF NOT EXISTS ix_orders_region      ON {{BUSINESS_SCHEMA}}.orders (region);
CREATE INDEX IF NOT EXISTS ix_orders_status      ON {{BUSINESS_SCHEMA}}.orders (status);
CREATE INDEX IF NOT EXISTS ix_customers_segment  ON {{BUSINESS_SCHEMA}}.customers (segment);
CREATE INDEX IF NOT EXISTS ix_targets_lookup     ON {{BUSINESS_SCHEMA}}.sales_targets (region, fiscal_year, quarter);
