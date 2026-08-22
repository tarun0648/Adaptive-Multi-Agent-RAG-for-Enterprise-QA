"""Typed exception hierarchy for ARGUS.

Every failure the application raises deliberately descends from :class:`ArgusError`
so that exactly one place -- :mod:`argus.api.exception_handlers` -- decides how a
failure becomes an HTTP response. Route handlers therefore never build error
responses by hand, which is what keeps the error envelope identical across the
whole API (the frontend in Phase 9 depends on that).

The rule that makes this work: ``ArgusError`` carries the HTTP status as class
data, not as a constructor argument. Adding a new failure mode means adding a
subclass here, not editing a translation table somewhere else.
"""

from __future__ import annotations

from typing import Any, ClassVar

__all__ = [
    "ArgusError",
    "AuthenticationError",
    "AuthorizationError",
    "CacheError",
    "ConfigurationError",
    "DatabaseError",
    "DependencyError",
    "InvalidRequestError",
    "LLMError",
    "NotFoundError",
    "OperationTimeoutError",
    "RateLimitedError",
    "VectorStoreError",
]


class ArgusError(Exception):
    """Base class for every error ARGUS raises on purpose.

    Attributes:
        code: Stable machine-readable identifier. Clients switch on this, never on
            the human-readable message, so it must not change once shipped.
        http_status: Status used when this error escapes to the API boundary.
        expose_message: Whether ``message`` is safe to return to the caller. Errors
            that may embed internal detail (database, cache, vector store) set this
            to ``False`` and a generic message is returned instead.
    """

    code: ClassVar[str] = "argus_error"
    http_status: ClassVar[int] = 500
    expose_message: ClassVar[bool] = True

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}

    def __str__(self) -> str:
        """Render message and details together for logs."""
        if self.details:
            return f"{self.message} ({self.details})"
        return self.message


class ConfigurationError(ArgusError):
    """Configuration is missing or invalid.

    Raised at import/startup time, never mid-request: a misconfigured process
    should refuse to start rather than fail one request in ten.
    """

    code = "configuration_error"
    http_status = 500


class InvalidRequestError(ArgusError):
    """The caller sent something the application cannot act on."""

    code = "invalid_request"
    http_status = 400


class NotFoundError(ArgusError):
    """A requested resource does not exist, or the caller may not know that it does.

    Note the second half: in a multi-tenant system, "exists but you lack access"
    and "does not exist" must be indistinguishable to the caller, otherwise the
    404/403 split becomes an existence oracle across tenants. Phase 2's
    authorization layer raises this rather than a 403 for cross-org reads.
    """

    code = "not_found"
    http_status = 404


class AuthenticationError(ArgusError):
    """The caller is not authenticated, or the credential presented is invalid.

    The message is deliberately uniform across "no such user", "wrong password"
    and "inactive account". Distinguishing them turns the login endpoint into an
    account-existence oracle.
    """

    code = "authentication_failed"
    http_status = 401


class AuthorizationError(ArgusError):
    """The caller is authenticated but not allowed to do this."""

    code = "permission_denied"
    http_status = 403


class RateLimitedError(ArgusError):
    """The caller has exceeded a rate limit."""

    code = "rate_limited"
    http_status = 429


class DependencyError(ArgusError):
    """A downstream dependency failed.

    ``expose_message`` is off for the whole branch: driver exceptions routinely
    contain hostnames, credentials fragments and SQL, none of which belongs in an
    HTTP response body.
    """

    code = "dependency_error"
    http_status = 503
    expose_message = False

    def __init__(
        self,
        message: str,
        *,
        dependency: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.dependency = dependency


class DatabaseError(DependencyError):
    """MySQL is unreachable or rejected an operation."""

    code = "database_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, dependency="mysql", details=details)


class CacheError(DependencyError):
    """Redis is unreachable or rejected an operation."""

    code = "cache_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, dependency="redis", details=details)


class VectorStoreError(DependencyError):
    """Qdrant is unreachable or rejected an operation."""

    code = "vector_store_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, dependency="qdrant", details=details)


class LLMError(DependencyError):
    """The language model provider failed.

    Lives here rather than in :mod:`argus.llm` so the exception hierarchy has one
    home and the API boundary needs to import exactly one module.
    """

    code = "llm_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, dependency="llm", details=details)


class OperationTimeoutError(ArgusError):
    """An operation exceeded its deadline.

    Distinct from :class:`DependencyError` because a timeout is a statement about
    our own budget, not about the dependency being down -- the retry policy in
    Phase 4 treats the two differently.
    """

    code = "timeout"
    http_status = 504
    expose_message = True
