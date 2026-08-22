"""Structured logging.

Logs are JSON by default because they are read by machines first (Phase 10 ships
them to a log aggregator) and by humans second. ``console`` format exists for
local development where a human is the only reader.

The request id is *not* passed through function signatures. It lives in a
:class:`~contextvars.ContextVar` that a structlog processor reads on every event,
so a log line emitted five frames deep inside the retrieval layer is still
correlated with the HTTP request that caused it, without that layer knowing an
HTTP request exists. The same mechanism carries the trace id in Phase 4.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog
from structlog.types import EventDict, Processor

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
trace_id_var: ContextVar[str | None] = ContextVar("trace_id", default=None)


def add_correlation_ids(
    _logger: Any,
    _method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Attach the ambient request and trace ids to every event that has them."""
    request_id = request_id_var.get()
    if request_id is not None:
        event_dict.setdefault("request_id", request_id)
    trace_id = trace_id_var.get()
    if trace_id is not None:
        event_dict.setdefault("trace_id", trace_id)
    return event_dict


def configure_logging(
    *,
    level: str = "INFO",
    log_format: str = "json",
) -> None:
    """Configure structlog and route the standard library through it.

    Routing stdlib logging through structlog matters more than it looks: uvicorn,
    SQLAlchemy and the Qdrant client all log via ``logging``. Without this, half
    the output would be JSON and half would be plain text, which breaks any log
    query that assumes one format.
    """
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        add_correlation_ids,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    renderer: Processor = (
        structlog.processors.JSONRenderer()
        if log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    # Replace rather than append: uvicorn installs its own handlers, and leaving
    # them attached would emit every line twice in two different formats.
    root.handlers = [handler]
    root.setLevel(level)

    for noisy in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(noisy)
        logger.handlers = []
        logger.propagate = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound logger for a module."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
