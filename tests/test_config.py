"""Configuration: DSN construction and secret masking.

A malformed DSN is the single most common reason a deployment fails to boot, and
a leaked password in a log is the single most common reason it fails an audit,
so both are pinned here.
"""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings


def test_defaults_are_usable() -> None:
    settings = Settings()
    assert settings.business_schema == "business"
    assert settings.rag_schema == "business_rag" or settings.rag_schema == "rag"
    assert settings.embedding_dim > 0
    assert 0.0 <= settings.retrieval_alpha <= 1.0
    assert settings.chunk_overlap < settings.chunk_size
    assert settings.sql_max_rows > 0


def test_get_settings_is_cached_and_stable() -> None:
    assert get_settings() is get_settings()


class TestDsn:
    def test_component_form(self) -> None:
        settings = Settings(
            postgres_host="db",
            postgres_port=5433,
            postgres_db="analytics",
            postgres_user="svc",
            postgres_password="s3cret",
        )
        assert settings.sqlalchemy_dsn == "postgresql+psycopg://svc:s3cret@db:5433/analytics"

    def test_password_with_special_chars_is_encoded(self) -> None:
        settings = Settings(postgres_password="p@ss:w/rd?#")
        dsn = settings.sqlalchemy_dsn
        # A raw special character would terminate or re-parse the DSN.
        assert "@db" in dsn or "@localhost" in dsn
        assert "p%40ss%3Aw%2Frd%3F%23" in dsn

    def test_explicit_dsn_wins_over_components(self) -> None:
        settings = Settings(
            database_url="postgresql://someone:pw@elsewhere:6543/otherdb",
            postgres_host="ignored",
        )
        assert "elsewhere:6543/otherdb" in settings.sqlalchemy_dsn

    def test_explicit_dsn_driver_is_forced_to_psycopg(self) -> None:
        settings = Settings(database_url="postgresql+asyncpg://u:p@h:5432/d")
        assert settings.sqlalchemy_dsn.startswith("postgresql+psycopg://")
        assert "asyncpg" not in settings.sqlalchemy_dsn

    @pytest.mark.parametrize(
        "supplied",
        [
            "postgresql://u:p@h:5432/d",
            "postgres://u:p@h:5432/d",
            "postgresql+psycopg2://u:p@h:5432/d",
            "postgresql+asyncpg://u:p@h:5432/d",
        ],
    )
    def test_all_dsn_spellings_normalise(self, supplied: str) -> None:
        assert Settings(database_url=supplied).sqlalchemy_dsn.startswith("postgresql+psycopg://")

    def test_driver_is_psycopg(self) -> None:
        # The default driver is the installed one; pgvector needs psycopg3.
        assert Settings().sqlalchemy_dsn.startswith("postgresql+psycopg://")

    def test_psycopg_dsn_drops_the_driver_tag(self) -> None:
        # psycopg.connect() rejects "+psycopg".
        assert "+" not in Settings().psycopg_dsn

    @pytest.mark.parametrize("masked_expected", ["***"])
    def test_masked_dsn_hides_password(self, masked_expected: str) -> None:
        settings = Settings(postgres_password="topsecret")
        masked = settings.masked_dsn()
        assert "topsecret" not in masked
        assert masked_expected in masked

    def test_masked_dsn_keeps_host_and_db_for_debugging(self) -> None:
        masked = Settings(postgres_host="h", postgres_db="d").masked_dsn()
        assert "h" in masked and "d" in masked

    def test_masked_dsn_tolerates_missing_credentials(self) -> None:
        assert isinstance(Settings().masked_dsn(), str)


def test_credential_requirement_is_enforced() -> None:
    with pytest.raises(RuntimeError):
        Settings(openai_api_key="").require_llm_credentials()


def test_credential_requirement_passes_with_key() -> None:
    Settings(openai_api_key="sk-present").require_llm_credentials()


def test_embedding_dim_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Settings(embedding_dim=0)


def test_alpha_is_clamped_or_validated() -> None:
    with pytest.raises(ValueError):
        Settings(retrieval_alpha=1.5)


def test_overlap_cannot_exceed_chunk_size() -> None:
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100)
