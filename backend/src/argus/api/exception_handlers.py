"""The single place where an exception becomes an HTTP response.

Every handler emits the same envelope so the Phase 9 frontend can parse one
shape. Two rules are enforced here and nowhere else:

* An unexpected exception never leaks its message to the caller. It is logged in
  full with a traceback, and the caller gets the request id to quote in a bug
  report.
* ``DependencyError`` messages are suppressed for the same reason -- driver
  exceptions carry hostnames, SQL fragments and occasionally credentials.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from argus.errors import ArgusError
from argus.logging import get_logger, request_id_var

logger = get_logger(__name__)

GENERIC_MESSAGE = "The request could not be completed. Quote the request id when reporting this."


class ErrorBody(BaseModel):
    """The error envelope returned by every failing endpoint."""

    code: str
    message: str
    details: dict[str, Any] = {}
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Top-level error response wrapper."""

    error: ErrorBody


def _render(
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(
            code=code,
            message=message,
            details=details or {},
            request_id=request_id_var.get(),
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


async def handle_argus_error(_request: Request, exc: Exception) -> JSONResponse:
    """Translate a deliberate ARGUS failure into its declared HTTP response."""
    assert isinstance(exc, ArgusError)  # noqa: S101 - registered only for ArgusError
    log = logger.bind(error_code=exc.code, error_details=exc.details)
    if exc.http_status >= 500:
        log.error("argus_error", exc_info=exc)
    else:
        log.info("argus_error", error_message=exc.message)
    return _render(
        status_code=exc.http_status,
        code=exc.code,
        message=exc.message if exc.expose_message else GENERIC_MESSAGE,
        details=exc.details if exc.expose_message else {},
    )


async def handle_validation_error(_request: Request, exc: Exception) -> JSONResponse:
    """Translate FastAPI request validation failures into the standard envelope."""
    assert isinstance(exc, RequestValidationError)  # noqa: S101
    return _render(
        status_code=422,
        code="invalid_request",
        message="Request validation failed.",
        # jsonable-safe: pydantic puts exception objects in ctx, which JSON cannot
        # serialise, so only the primitive fields are forwarded.
        details={
            "errors": [
                {
                    "location": list(error.get("loc", ())),
                    "message": error.get("msg", ""),
                    "type": error.get("type", ""),
                }
                for error in exc.errors()
            ]
        },
    )


async def handle_http_exception(_request: Request, exc: Exception) -> JSONResponse:
    """Translate Starlette's own HTTPException (404 routing, 405, ...)."""
    assert isinstance(exc, StarletteHTTPException)  # noqa: S101
    return _render(
        status_code=exc.status_code,
        code=f"http_{exc.status_code}",
        message=str(exc.detail),
    )


async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    """Last resort: log everything, tell the caller nothing."""
    logger.error("unhandled_exception", exc_info=exc)
    return _render(status_code=500, code="internal_error", message=GENERIC_MESSAGE)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach every handler to ``app``."""
    app.add_exception_handler(ArgusError, handle_argus_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, handle_http_exception)
    app.add_exception_handler(Exception, handle_unexpected_error)
