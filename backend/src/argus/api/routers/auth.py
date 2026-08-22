"""Authentication endpoints.

These are the only unauthenticated routes in the application, and they are listed
explicitly in the route protection test's allowlist so that "unauthenticated" is
a deliberate, reviewed property rather than an oversight.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.exc import SQLAlchemyError

from argus.api.dependencies import RedisDep, SettingsDep
from argus.audit.context import AuditActor, current_actor
from argus.auth import service as auth_service
from argus.auth.service import RequestMetadata
from argus.auth.tokens import decode_access_token
from argus.db.enums import Role
from argus.db.session import SessionDep
from argus.errors import ArgusError
from argus.logging import get_logger
from argus.permissions.capabilities import capabilities_for
from argus.permissions.dependencies import CurrentUser, client_ip

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    """Credentials for a login attempt."""

    organization_slug: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=1, max_length=1024)


class TokenResponse(BaseModel):
    """An issued token pair."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth token_type field, not a secret
    access_expires_at: datetime
    refresh_expires_at: datetime


class RefreshRequest(BaseModel):
    """A refresh token being exchanged."""

    refresh_token: str = Field(min_length=1, max_length=1024)


class LogoutRequest(BaseModel):
    """Optional refresh token to revoke alongside the access token."""

    refresh_token: str | None = None


class CurrentUserResponse(BaseModel):
    """The authenticated user's own profile."""

    id: int
    org_id: int
    email: str
    full_name: str
    role: Role
    is_active: bool
    last_login_at: datetime | None
    capabilities: list[str]


async def _commit_security_events(session: SessionDep) -> None:
    """Persist writes made before a failure, then let the failure propagate.

    Failed logins and refresh-token reuse both write something that must outlive
    the request: an audit row, and -- for reuse -- the revocation of the whole
    token family. Both are written into the request's session, and the
    AuthenticationError that follows would otherwise roll them back. The effect
    was subtle and bad: reuse detection returned 401 and looked like it worked,
    while the stolen family stayed live. The auth API tests assert both halves.
    """
    try:
        await session.commit()
    except SQLAlchemyError as exc:
        await session.rollback()
        logger.error("security_event_commit_failed", error=str(exc))


def _metadata(request: Request) -> RequestMetadata:
    return RequestMetadata(
        ip_address=client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )


@router.post("/login", response_model=TokenResponse, summary="Exchange credentials for tokens")
async def login(
    payload: LoginRequest,
    request: Request,
    session: SessionDep,
    redis: RedisDep,
    settings: SettingsDep,
) -> TokenResponse:
    """Authenticate and issue an access/refresh pair.

    The organisation slug is part of the credential because email addresses are
    unique per tenant, not globally.
    """
    try:
        result = await auth_service.login(
            session,
            redis,
            organization_slug=payload.organization_slug,
            email=payload.email,
            password=payload.password,
            metadata=_metadata(request),
            settings=settings,
        )
    except ArgusError:
        await _commit_security_events(session)
        raise
    # Committed here rather than by middleware so the login, its audit row and
    # the new refresh token land in one transaction.
    await session.commit()
    return TokenResponse(
        access_token=result.access_token,
        refresh_token=result.refresh_token,
        access_expires_at=result.access_expires_at,
        refresh_expires_at=result.refresh_expires_at,
    )


@router.post("/refresh", response_model=TokenResponse, summary="Rotate a refresh token")
async def refresh(
    payload: RefreshRequest,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
) -> TokenResponse:
    """Exchange a refresh token for a new pair, revoking the one presented."""
    try:
        result = await auth_service.refresh_session(
            session,
            refresh_token=payload.refresh_token,
            metadata=_metadata(request),
            settings=settings,
        )
    except ArgusError:
        await _commit_security_events(session)
        raise
    await session.commit()
    return TokenResponse(
        access_token=result.access_token,
        refresh_token=result.refresh_token,
        access_expires_at=result.access_expires_at,
        refresh_expires_at=result.refresh_expires_at,
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="End the session")
async def logout(
    payload: LogoutRequest,
    request: Request,
    user: CurrentUser,
    session: SessionDep,
    redis: RedisDep,
    settings: SettingsDep,
) -> Response:
    """Revoke the refresh family and deny the presented access token."""
    authorization = request.headers.get("authorization", "")
    access_jti: str | None = None
    access_expires_at: datetime | None = None
    if authorization.lower().startswith("bearer "):
        claims = decode_access_token(authorization.split(" ", 1)[1], settings.auth)
        access_jti = claims.jti
        access_expires_at = datetime.fromtimestamp(claims.expires_at, tz=UTC)

    actor = current_actor() or AuditActor(user_id=user.id, email=user.email, org_id=user.org_id)
    await auth_service.logout(
        session,
        redis,
        refresh_token=payload.refresh_token,
        access_jti=access_jti,
        access_expires_at=access_expires_at,
        actor=actor,
    )
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=CurrentUserResponse, summary="The authenticated user")
async def me(user: CurrentUser) -> CurrentUserResponse:
    """Return the caller's own profile and effective capabilities.

    Authenticated but not capability-gated: every role may read itself, and a
    capability check here would be circular.
    """
    return CurrentUserResponse(
        id=user.id,
        org_id=user.org_id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        is_active=user.is_active,
        last_login_at=user.last_login_at,
        capabilities=sorted(str(c) for c in capabilities_for(user.role)),
    )
