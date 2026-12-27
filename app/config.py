"""Application configuration.

All tunables live here so that the rest of the codebase never reads ``os.environ``
directly. Values come from environment variables, optionally via a local ``.env``
file, and are validated once at import time into a frozen ``Settings`` object.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import Field, SecretStr, computed_field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

LogFormat = Literal["json", "console"]


class Settings(BaseSettings):
    """Runtime settings, populated from environment variables / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application -------------------------------------------------------
    app_name: str = "BI RAG Agent"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    environment: Literal["local", "docker", "test", "prod"] = "local"
    log_level: str = "INFO"
    log_format: LogFormat = "json"

    # --- LLM / embeddings --------------------------------------------------
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1200
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=1536, gt=0)

    # Optional split: embeddings often have a different provider/dimension than
    # chat (e.g. chat via OpenRouter, embeddings via OpenAI). Falls back to the
    # values above when unset, so a single-endpoint setup stays simple.
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr = SecretStr("")

    # OpenRouter (and similar gateways) attribute traffic using these headers.
    app_url: str | None = None
    app_title: str | None = None

    # --- PostgreSQL / pgvector --------------------------------------------
    database_url: str | None = None
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "bi_rag"
    postgres_user: str = "bi_rag"
    postgres_password: SecretStr = SecretStr("bi_rag_local_dev")
    postgres_pool_min: int = 1
    postgres_pool_max: int = 10
    db_echo: bool = False
    # Serverless cold starts run the ASGI lifespan on every new instance. Skip
    # the startup connectivity probe and schema bootstrap there, and run
    # `bi-rag db init` once against the database instead.
    skip_db_bootstrap: bool = False
    # Serve the static client in web/ from the FastAPI app itself. Set this on
    # platforms like Vercel so the UI works even if the CDN build step that
    # populates public/ did not run.
    serve_web_ui: bool = False
    # Without an explicit TCP connect timeout, a black-holed database (or a
    # paused free-tier instance) blocks a request for minutes. Every database
    # touch point is bounded so a dead database degrades fast instead of
    # stalling the API - this is what keeps a public demo responsive.
    db_connect_timeout_seconds: int = Field(default=5, ge=1, le=120)
    db_statement_timeout_ms: int = Field(default=30_000, ge=100)
    # How long a health probe result is reused before re-probing the database.
    health_check_cache_seconds: float = Field(default=5.0, ge=0.0)

    business_schema: str = "business"
    rag_schema: str = "rag"

    # --- chunking ----------------------------------------------------------
    chunk_size: int = 900
    chunk_overlap: int = 150
    chunk_min_size: int = 80

    # --- retrieval ---------------------------------------------------------
    retrieval_top_k: int = 8
    retrieval_candidate_k: int = 40
    retrieval_alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    rerank_enabled: bool = True
    rerank_model: str | None = None
    rerank_top_n: int = 5

    # --- text-to-SQL --------------------------------------------------------
    sql_max_rows: int = 200
    sql_timeout_seconds: int = 15
    sql_llm_model: str | None = None

    # --- agent -------------------------------------------------------------
    agent_max_iterations: int = 8
    agent_max_recursion: int = 12

    # --- evaluation ---------------------------------------------------------
    eval_dataset: str = "evals/golden_set.yaml"
    eval_output_dir: str = "eval_results"

    # --- CORS --------------------------------------------------------------
    # Empty by default: a wildcard origin on a public deployment lets any site
    # drive the API. Set CORS_ORIGINS explicitly (e.g. https://you.github.io).
    # NoDecode is required: pydantic-settings otherwise tries to JSON-parse any
    # complex-typed env var and raises before `_split_origins` can run, which
    # would make every real deployment crash on import with a comma list.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # --- public exposure / demo -------------------------------------------
    # Shared secret required on every mutating endpoint. Unset means open, which
    # is fine for localhost but never for a public deployment - see
    # `require_safe_exposure()`.
    api_key: SecretStr = SecretStr("")
    # Demo mode: registers only the read/query surface. Ingestion, admin and
    # maintenance routes are not mounted at all, so they 404 rather than merely
    # requiring a token.
    demo_read_only: bool = False
    # Token-bucket limit on the LLM-backed endpoints, per client IP.
    rate_limit_enabled: bool = True
    ask_rate_limit_per_minute: int = Field(default=20, ge=0)

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, v: int, info) -> int:
        size = info.data.get("chunk_size")
        if size is not None and v >= size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v):
        if isinstance(v, str):
            text = v.strip()
            if not text:
                return []
            # Accept both a bare comma list and a JSON array, since this is a
            # common way to get the quoting wrong in a hosting dashboard.
            if text.startswith("["):
                try:
                    decoded = json.loads(text)
                except json.JSONDecodeError:
                    decoded = None
                if isinstance(decoded, list):
                    return [str(item).strip() for item in decoded if str(item).strip()]
            # Fall back to a comma list, tolerating `[a, b]`, 'a' and "a" forms
            # so a mis-quoted value in a hosting dashboard still works.
            return [
                item.strip().strip("'\"").strip()
                for item in text.strip("[]").split(",")
                if item.strip().strip("'\"")
            ]
        return v

    @field_validator("rerank_model", mode="before")
    @classmethod
    def _blank_rerank_model_is_none(cls, v):
        return v or None

    @field_validator("sql_llm_model", mode="before")
    @classmethod
    def _blank_sql_model_is_none(cls, v):
        return v or None

    @field_validator("openai_base_url", mode="before")
    @classmethod
    def _blank_base_url_is_none(cls, v):
        return v or None

    @field_validator("embedding_base_url", "app_url", "app_title", mode="before")
    @classmethod
    def _blank_optional_str_is_none(cls, v):
        return v or None

    # ------------------------------------------------------------------ #
    # Derived values
    # ------------------------------------------------------------------ #
    @computed_field  # type: ignore[prop-decorator]
    @property
    def sqlalchemy_dsn(self) -> str:
        """SQLAlchemy DSN (psycopg3 driver)."""
        if self.database_url:
            return self._normalise_dsn(self.database_url)
        return (
            f"postgresql+psycopg://{quote(self.postgres_user, safe='')}:"
            f"{quote(self.postgres_password.get_secret_value(), safe='')}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def psycopg_dsn(self) -> str:
        """Plain libpq DSN, used by pgvector/langchain-postgres which wants psycopg."""
        return self.sqlalchemy_dsn.replace("postgresql+psycopg://", "postgresql://")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def llm_effective_model(self) -> str:
        """Model used by the text-to-SQL layer; falls back to the chat model."""
        return self.sql_llm_model or self.llm_model

    @computed_field  # type: ignore[prop-decorator]
    @property
    def embedding_client_base_url(self) -> str | None:
        """Base URL for the embedding client (defaults to the chat endpoint)."""
        return self.embedding_base_url or self.openai_base_url

    @computed_field  # type: ignore[prop-decorator]
    @property
    def embedding_client_api_key(self) -> SecretStr:
        """API key for the embedding client (defaults to the chat key)."""
        return self.embedding_api_key or self.openai_api_key

    @computed_field  # type: ignore[prop-decorator]
    @property
    def client_headers(self) -> dict[str, str]:
        """Attribution headers expected by OpenRouter and similar gateways.

        OpenRouter uses ``HTTP-Referer`` and ``X-Title`` to attribute requests to
        an app. They are optional, but sending them gets you listed on the
        provider's app page.
        """
        headers: dict[str, str] = {}
        if self.app_url:
            headers["HTTP-Referer"] = self.app_url
        if self.app_title:
            headers["X-Title"] = self.app_title
        return headers

    @staticmethod
    def _normalise_dsn(dsn: str) -> str:
        """Force the psycopg3 async driver regardless of what the user supplied."""
        for async_driver in ("postgresql+psycopg://", "postgresql+asyncpg://"):
            if dsn.startswith(async_driver):
                return dsn.replace(async_driver, "postgresql+psycopg://", 1)
        for sync_driver in ("postgresql://", "postgres://", "postgresql+psycopg2://"):
            if dsn.startswith(sync_driver):
                return dsn.replace(sync_driver, "postgresql+psycopg://", 1)
        return dsn

    def masked_dsn(self) -> str:
        """DSN with the password redacted, safe to log."""
        dsn = self.sqlalchemy_dsn
        if "@" not in dsn:
            return dsn
        creds, _, host = dsn.partition("://")[2].partition("@")
        if ":" in creds:
            user, _, _ = creds.partition(":")
            creds = f"{user}:***"
        return f"{dsn.split('://')[0]}://{creds}@{host}"

    def require_llm_credentials(self) -> None:
        """Fail fast with an actionable message when the API key is missing.

        A base URL alone is enough for an OpenAI-compatible local server
        (Ollama, vLLM, LM Studio), so it satisfies the requirement.
        """
        if self.openai_api_key.get_secret_value() or self.openai_base_url:
            return
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or point OPENAI_BASE_URL at a local OpenAI-compatible server."
        )

    def require_safe_exposure(self) -> None:
        """Refuse to run a publicly-reachable API with unguarded write routes.

        A production deployment that mounts ``/ingest/*`` and
        ``/admin/maintenance/reset`` without a token is an open delete button
        plus an unmetered LLM proxy. Failing at boot is far cheaper than
        discovering it from a bill.
        """
        if self.environment != "prod":
            return
        if self.demo_read_only:
            return
        if not self.api_key.get_secret_value():
            raise RuntimeError(
                "Refusing to start: ENVIRONMENT=prod with no API_KEY set. Either set "
                "API_KEY to protect the mutating endpoints, or set DEMO_READ_ONLY=true "
                "to expose only the query surface."
            )
        if "*" in self.cors_origins:
            raise RuntimeError(
                "Refusing to start: CORS_ORIGINS contains '*' in production. "
                "List the exact origins allowed to call the API."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor (safe to use as a FastAPI dependency)."""
    return Settings()
