"""Request-scoped middleware.

Written as raw ASGI rather than Starlette's ``BaseHTTPMiddleware``. That is a
deliberate choice with a real cost attached: ``BaseHTTPMiddleware`` wraps the
response in an anyio memory stream, which breaks token-by-token server-sent
events and swallows ``ContextVar`` writes made downstream. Phase 5 streams answers
over SSE and Phase 4 propagates a trace id through a ``ContextVar``, so both of
those failure modes would land squarely on this project. Raw ASGI avoids them.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from argus.logging import get_logger, request_id_var

logger = get_logger(__name__)

# An inbound correlation id is attacker-controlled input that ends up in logs.
# Restricting it to this alphabet and length prevents log injection (newlines
# forging log entries) and unbounded-size log lines.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def sanitize_request_id(candidate: str | None) -> str:
    """Return ``candidate`` if it is a safe correlation id, else a fresh UUID4."""
    if candidate and _SAFE_REQUEST_ID.match(candidate):
        return candidate
    return str(uuid.uuid4())


class RequestContextMiddleware:
    """Assign a request id, expose it to logs and the response, and log the access."""

    def __init__(self, app: ASGIApp, *, header_name: str = "X-Request-ID") -> None:
        self.app = app
        self.header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI event stream."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = sanitize_request_id(headers.get(self.header_name))
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                MutableHeaders(scope=message).append(self.header_name, request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            log_fields: dict[str, Any] = {
                "http_method": scope.get("method"),
                "http_path": scope.get("path"),
                "http_status": status_code,
                "duration_ms": round(duration_ms, 2),
            }
            # 5xx is our fault and deserves attention; everything else is traffic.
            if status_code >= 500:
                logger.error("request_completed", **log_fields)
            else:
                logger.info("request_completed", **log_fields)
            request_id_var.reset(token)
