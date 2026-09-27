"""LLM and embedding clients.

Caching wrappers avoid re-instantiating clients per request. LangChain runnables
are themselves thread-safe, so a single instance is shared process-wide.
"""

from __future__ import annotations

import threading

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import get_settings

_lock = threading.Lock()
_chat_model: BaseChatModel | None = None
_sql_model: BaseChatModel | None = None
_embeddings: OpenAIEmbeddings | None = None


def _client_kwargs() -> dict:
    settings = get_settings()
    settings.require_llm_credentials()
    return {
        "api_key": settings.openai_api_key.get_secret_value(),
        "base_url": settings.openai_base_url,
        "default_headers": settings.client_headers or None,
    }


def _embedding_client_kwargs() -> dict:
    """Credentials for the embedding client.

    Kept separate from chat so a gateway can serve chat (OpenRouter, say) while
    embeddings stay on a dedicated endpoint, and vice versa.
    """
    settings = get_settings()
    return {
        "api_key": settings.embedding_client_api_key.get_secret_value(),
        "base_url": settings.embedding_client_base_url,
        "default_headers": settings.client_headers or None,
    }


def get_chat_model() -> BaseChatModel:
    """Main conversational model used by the agent."""
    global _chat_model
    with _lock:
        if _chat_model is None:
            settings = get_settings()
            _chat_model = ChatOpenAI(
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                **_client_kwargs(),
            )
        return _chat_model


def get_sql_model() -> BaseChatModel:
    """Model used for text-to-SQL. Overridable so a stronger model can be used."""
    global _sql_model
    with _lock:
        if _sql_model is None:
            settings = get_settings()
            model = settings.llm_effective_model
            if model == settings.llm_model and _chat_model is not None:
                return _chat_model
            _sql_model = ChatOpenAI(
                model=model,
                temperature=0.0,
                max_tokens=600,
                **_client_kwargs(),
            )
        return _sql_model


def get_embeddings() -> OpenAIEmbeddings:
    """Embedding client. Dimension is pinned so pgvector index mismatches fail loudly."""
    global _embeddings
    with _lock:
        if _embeddings is None:
            settings = get_settings()
            kwargs = _embedding_client_kwargs()
            if not kwargs["api_key"] and not kwargs["base_url"]:
                raise RuntimeError(
                    "No embedding credentials configured. Set OPENAI_API_KEY (or "
                    "EMBEDDING_API_KEY / EMBEDDING_BASE_URL) before ingesting."
                )
            _embeddings = OpenAIEmbeddings(
                model=settings.embedding_model,
                check_embedding_ctx_length=False,
                **kwargs,
            )
        return _embeddings


def reset_clients() -> None:
    """Drop cached clients (tests, or after a config change)."""
    global _chat_model, _sql_model, _embeddings
    with _lock:
        _chat_model = None
        _sql_model = None
        _embeddings = None


def llm_available() -> tuple[bool, str]:
    """Cheap capability probe for the health endpoint. Never raises."""
    settings = get_settings()
    if not settings.openai_api_key.get_secret_value() and not settings.openai_base_url:
        return False, "no chat credentials configured"
    return True, f"{settings.llm_model} via {settings.openai_base_url or 'api.openai.com'}"


def embeddings_available() -> tuple[bool, str]:
    """Separate probe: embeddings may be configured even when chat is not."""
    settings = get_settings()
    key = settings.embedding_client_api_key.get_secret_value()
    base = settings.embedding_client_base_url
    if not key and not base:
        return False, "no embedding credentials configured"
    return (
        True,
        f"{settings.embedding_model} ({settings.embedding_dim}d) via {base or 'api.openai.com'}",
    )


__all__ = [
    "embeddings_available",
    "get_chat_model",
    "get_embeddings",
    "get_sql_model",
    "llm_available",
    "reset_clients",
]
