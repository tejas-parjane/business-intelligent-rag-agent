"""Structured logging.

JSON in production (ingest into a log pipeline), pretty console locally. Bound
methods are exposed as module-level functions so call sites read
``log.info("ingest.done", source=...)`` rather than importing structlog directly.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_configured = False


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    """Idempotently configure structlog + stdlib logging."""
    global _configured
    if _configured:
        return

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )
    # uvicorn installs its own handlers; silence its access log duplication.
    for noisy in ("uvicorn.access",):
        logging.getLogger(noisy).handlers = []

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    if fmt == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty()))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str | None = None):
    return structlog.get_logger(name)


log = structlog.get_logger("app")

bind = log.bind
get_logger_ = get_logger


def reset() -> None:
    """Testing hook: allow reconfiguration."""
    global _configured
    _configured = False


__all__ = ["bind", "configure_logging", "get_logger", "log", "reset"]
