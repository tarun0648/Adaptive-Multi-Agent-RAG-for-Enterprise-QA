"""FastAPI dependencies for authentication and authorization.

``require_permission`` is a callable class rather than a closure, for one
practical reason: the class instance carries the capabilities it enforces as
inspectable data. That is what lets
``tests/test_route_protection.py`` walk every route in the application and prove
that none of them is unprotected -- a closure would be opaque, and the test would
have nothing to assert against.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from argus.api.dependencies import RedisDep, SettingsDep
from argus.audit.context import AuditActor, use_actor
from argus.audit.service import record_event
from argus.auth import denylist
from argus.auth.tokens import decode_access_token
from argus.db.enums import AuditAction
from argus.db.models.user import User
from argus.db.session import SessionDep
from argus.errors import AuthenticationError, AuthorizationError
from argus.logging import get_logger, request_id_var
from argus.permissions.capabilities import Capability, capabilities_for

logger = get_logger(__name__)

# auto_error=False so a missing header raises our AuthenticationError with the
# standard envelope, rather than Starlette's bare 403 with a different shape.
bearer_scheme = HTTPBearer(auto_error=False)

BearerDep = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]


def client_ip(request: Request) -> str:
    """Best-effort client address.

    ``X-Forwarded-For`` is trusted only because Phase 11 puts nginx in front and
    nginx overwrites it. Behind an untrusted proxy this header is caller-supplied
    and would let an attacker evade IP rate limiting by rotating it, so this
    assumption is recorded here and re-checked in Phase 11.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def get_current_user(
    request: Request,
    credentials: BearerDep,
    session: SessionDep,
    redis: RedisDep,
    settings: SettingsDep,
) -> AsyncIterator[User]:
    """Authenticate the caller and bind them as the audit actor.

    A generator dependency so the actor ContextVar is reset when the request
    finishes, whether it succeeded or raised. Without the reset, a later task
    reusing the context could attribute an action to the wrong person.
    """
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Authentication required.")

    claims = decode_access_token(credentials.credentials, settings.auth)

    # Fail closed: if the denylist is unreachable we cannot prove this token was
    # not revoked, and CacheError propagates rather than being read as "fine".
    if await denylist.is_revoked(redis, claims.jti):
        raise AuthenticationError("Access token has been revoked.")

    user = (
        await session.execute(select(User).where(User.id == claims.user_id))
    ).scalar_one_or_none()

    # The token asserts org and role, but existence and active status are checked
    # against the database on every request -- otherwise a deactivated user keeps
    # working until their access token expires.
    if user is None or not user.is_active:
        raise AuthenticationError("Access token is invalid.")
    if user.org_id != claims.org_id or user.role != claims.role:
        # The token disagrees with the database: the user was moved or their role
        # changed after it was issued. Reject rather than pick a side.
        raise AuthenticationError("Access token is no longer valid for this account.")

    actor = AuditActor(
        user_id=user.id,
        email=user.email,
        org_id=user.org_id,
        ip_address=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        request_id=request_id_var.get(),
    )
    with use_actor(actor):
        yield user


CurrentUser = Annotated[User, Depends(get_current_user)]


async def _record_denial(
    request: Request,
    user: User,
    missing: frozenset[str],
) -> None:
    """Write a permission denial to the audit log in its own transaction.

    The request's own session is about to be rolled back by the raised
    :class:`AuthorizationError`, which would take the audit row with it. A denial
    is precisely the kind of event that must survive the failure of the request
    that caused it, so it gets its own short-lived session.
    """
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with factory() as audit_session:
        await record_event(
            audit_session,
            action=AuditAction.PERMISSION_DENIED,
            resource_type="endpoint",
            resource_id=request.url.path,
            actor=AuditActor(
                user_id=user.id,
                email=user.email,
                org_id=user.org_id,
                ip_address=client_ip(request),
                user_agent=request.headers.get("user-agent"),
                request_id=request_id_var.get(),
            ),
            org_id=user.org_id,
            context={
                "method": request.method,
                "missing_capabilities": sorted(missing),
                "role": user.role.value,
            },
        )
        await audit_session.commit()


class RequirePermission:
    """Dependency asserting the caller's role carries every listed capability.

    Attributes:
        capabilities: What this instance enforces. Read by the route protection
            test, which is why it is a public attribute rather than a closure
            variable.
    """

    def __init__(self, *capabilities: Capability) -> None:
        if not capabilities:
            # A no-capability check would look protected and enforce nothing --
            # the exact failure the route protection test exists to prevent.
            raise ValueError("require_permission needs at least one capability")
        self.capabilities: frozenset[str] = frozenset(str(c) for c in capabilities)

    async def __call__(self, request: Request, user: CurrentUser) -> User:
        """Authorize the request, or raise."""
        held = {str(c) for c in capabilities_for(user.role)}
        missing = frozenset(self.capabilities - held)
        if missing:
            await _record_denial(request, user, missing)
            logger.info(
                "permission_denied",
                user_id=user.id,
                role=user.role.value,
                missing=sorted(missing),
                path=request.url.path,
            )
            raise AuthorizationError(
                "You do not have permission to perform this action.",
                details={"required": sorted(self.capabilities)},
            )
        return user


def require_permission(*capabilities: Capability) -> RequirePermission:
    """Build an authorization dependency for the given capabilities."""
    return RequirePermission(*capabilities)
