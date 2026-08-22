"""Login, refresh and logout.

The refresh flow implements OAuth 2.0 rotation with reuse detection (RFC 9700's
recommendation). Every refresh mints a new token and revokes the one presented,
with all descendants of a single login sharing a ``family_id``. Presenting a
token that has already been rotated means one of two things -- an attacker
replaying a stolen token, or a buggy client -- and since we cannot tell which,
the safe response is the same: revoke the whole family and force a fresh login.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from redis.asyncio import Redis
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from argus.audit.context import AuditActor
from argus.audit.service import record_event
from argus.auth import denylist, passwords, rate_limit, tokens
from argus.config import Settings
from argus.db.enums import AuditAction
from argus.db.models.organization import Organization
from argus.db.models.user import RefreshToken, User
from argus.errors import AuthenticationError, RateLimitedError
from argus.logging import get_logger

logger = get_logger(__name__)

# Returned for every failed login regardless of cause. Distinguishing "no such
# organisation", "no such user", "wrong password" and "account disabled" turns
# this endpoint into an account-existence oracle.
INVALID_CREDENTIALS = "Invalid organisation, email or password."


@dataclass(frozen=True)
class AuthenticatedSession:
    """What a successful login or refresh hands back to the caller."""

    user: User
    access_token: str
    access_expires_at: datetime
    refresh_token: str
    refresh_expires_at: datetime


@dataclass(frozen=True)
class RequestMetadata:
    """Where a request came from, recorded for audit and forensics."""

    ip_address: str
    user_agent: str | None = None


async def login(
    session: AsyncSession,
    redis: Redis,
    *,
    organization_slug: str,
    email: str,
    password: str,
    metadata: RequestMetadata,
    settings: Settings,
) -> AuthenticatedSession:
    """Authenticate a user and issue a token pair.

    The organisation is part of the credential because email is unique per
    tenant, not globally: the same person may legitimately hold accounts in two
    organisations, and picking one for them would be a guess.

    Raises:
        RateLimitedError: too many recent attempts for this identity or IP.
        AuthenticationError: for every other failure, with one message.
    """
    identity = f"{organization_slug}:{email}"
    decision = await rate_limit.check_login_rate_limit(
        redis,
        identity=identity,
        ip_address=metadata.ip_address,
        settings=settings.auth,
    )
    if not decision.allowed:
        logger.warning("login_rate_limited", ip_address=metadata.ip_address)
        raise RateLimitedError(
            "Too many login attempts. Try again later.",
            details={"retry_after_seconds": decision.retry_after_seconds},
        )

    user = (
        await session.execute(
            select(User)
            .join(Organization, Organization.id == User.org_id)
            .where(
                Organization.slug == organization_slug,
                Organization.is_active.is_(True),
                User.email == email,
            )
        )
    ).scalar_one_or_none()

    actor = AuditActor(
        user_id=user.id if user else None,
        email=email,
        org_id=user.org_id if user else None,
        ip_address=metadata.ip_address,
        user_agent=metadata.user_agent,
    )

    if user is None:
        # Spend the same CPU as a real verification so the response time does
        # not distinguish "no such account" from "wrong password".
        passwords.verify_dummy(settings.auth)
        await _record_failure(session, actor, email, reason="unknown_account")
        raise AuthenticationError(INVALID_CREDENTIALS)

    if not passwords.verify_password(user.password_hash, password, settings.auth):
        await _record_failure(session, actor, email, reason="bad_password")
        raise AuthenticationError(INVALID_CREDENTIALS)

    if not user.is_active:
        await _record_failure(session, actor, email, reason="inactive_account")
        raise AuthenticationError(INVALID_CREDENTIALS)

    # Transparently upgrade the stored hash if the cost parameters have been
    # raised since it was written. This is the only moment the plaintext exists.
    if passwords.needs_rehash(user.password_hash, settings.auth):
        user.password_hash = passwords.hash_password(password, settings.auth)

    user.last_login_at = datetime.now(UTC)

    issued = await _issue_pair(session, user=user, metadata=metadata, settings=settings)

    await record_event(
        session,
        action=AuditAction.LOGIN_SUCCEEDED,
        resource_type="user",
        resource_id=str(user.id),
        actor=actor,
        org_id=user.org_id,
    )
    await rate_limit.clear_login_rate_limit(
        redis, identity=identity, ip_address=metadata.ip_address
    )
    return issued


async def _record_failure(
    session: AsyncSession,
    actor: AuditActor,
    email: str,
    *,
    reason: str,
) -> None:
    """Record a failed login.

    The specific reason is written to the audit log even though it is never
    returned to the caller -- an operator investigating a break-in attempt needs
    to distinguish "someone is guessing passwords for a real account" from
    "someone is enumerating addresses".
    """
    await record_event(
        session,
        action=AuditAction.LOGIN_FAILED,
        resource_type="user",
        resource_id=str(actor.user_id) if actor.user_id else None,
        actor=actor,
        org_id=actor.org_id,
        context={"reason": reason, "email": email},
    )


async def _issue_pair(
    session: AsyncSession,
    *,
    user: User,
    metadata: RequestMetadata,
    settings: Settings,
    family_id: str | None = None,
) -> AuthenticatedSession:
    """Mint an access token and persist a new refresh token."""
    access = tokens.issue_access_token(
        user_id=user.id,
        org_id=user.org_id,
        role=user.role,
        settings=settings.auth,
    )
    refresh = tokens.issue_refresh_token(settings=settings.auth, family_id=family_id)

    session.add(
        RefreshToken(
            user_id=user.id,
            token_hash=refresh.token_hash,
            family_id=refresh.family_id,
            expires_at=refresh.expires_at,
            user_agent=metadata.user_agent,
            ip_address=metadata.ip_address,
        )
    )

    return AuthenticatedSession(
        user=user,
        access_token=access.token,
        access_expires_at=access.expires_at,
        refresh_token=refresh.token,
        refresh_expires_at=refresh.expires_at,
    )


async def refresh_session(
    session: AsyncSession,
    *,
    refresh_token: str,
    metadata: RequestMetadata,
    settings: Settings,
) -> AuthenticatedSession:
    """Rotate a refresh token, detecting reuse.

    Raises:
        AuthenticationError: if the token is unknown, expired, or already used.
    """
    token_hash = tokens.hash_refresh_token(refresh_token)
    # FOR UPDATE. Two requests arriving with the same refresh token would
    # otherwise both read it as unrevoked and both rotate, minting two live
    # families from one credential -- which defeats the entire point of rotation.
    # The second request blocks here, then re-reads the row with revoked_at set
    # and takes the reuse-detection path.
    stored = (
        await session.execute(
            select(RefreshToken).where(RefreshToken.token_hash == token_hash).with_for_update()
        )
    ).scalar_one_or_none()

    if stored is None:
        raise AuthenticationError("Refresh token is invalid.")

    user = (
        await session.execute(select(User).where(User.id == stored.user_id))
    ).scalar_one_or_none()
    actor = AuditActor(
        user_id=stored.user_id,
        email=user.email if user else None,
        org_id=user.org_id if user else None,
        ip_address=metadata.ip_address,
        user_agent=metadata.user_agent,
    )

    if stored.revoked_at is not None:
        # Reuse. Either a stolen token is being replayed, or the legitimate
        # client raced itself. We cannot tell them apart, and the cost of being
        # wrong in one direction (an attacker holds a live session) is far higher
        # than in the other (the user logs in again), so the whole family goes.
        await _revoke_family(session, stored.family_id)
        await record_event(
            session,
            action=AuditAction.TOKEN_REUSE_DETECTED,
            resource_type="refresh_token",
            resource_id=str(stored.id),
            actor=actor,
            org_id=actor.org_id,
            context={"family_id": stored.family_id},
        )
        logger.warning(
            "refresh_token_reuse_detected",
            user_id=stored.user_id,
            family_id=stored.family_id,
        )
        raise AuthenticationError("Refresh token is invalid.")

    if stored.expires_at <= datetime.now(UTC):
        raise AuthenticationError("Refresh token has expired.")

    if user is None or not user.is_active:
        await _revoke_family(session, stored.family_id)
        raise AuthenticationError("Refresh token is invalid.")

    issued = await _issue_pair(
        session,
        user=user,
        metadata=metadata,
        settings=settings,
        family_id=stored.family_id,
    )
    stored.revoked_at = datetime.now(UTC)
    # Flush so the replacement row has an id to point back to, making the
    # rotation chain reconstructable during an incident.
    await session.flush()
    replacement = (
        await session.execute(
            select(RefreshToken).where(
                RefreshToken.token_hash == tokens.hash_refresh_token(issued.refresh_token)
            )
        )
    ).scalar_one()
    stored.replaced_by_id = replacement.id

    await record_event(
        session,
        action=AuditAction.TOKEN_REFRESHED,
        resource_type="refresh_token",
        resource_id=str(stored.id),
        actor=actor,
        org_id=user.org_id,
    )
    return issued


async def _revoke_family(session: AsyncSession, family_id: str) -> None:
    """Revoke every unrevoked token descended from one login."""
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )


async def logout(
    session: AsyncSession,
    redis: Redis,
    *,
    refresh_token: str | None,
    access_jti: str | None,
    access_expires_at: datetime | None,
    actor: AuditActor,
) -> None:
    """End a session: revoke the refresh family and deny the access token.

    Both halves are needed. Revoking the refresh token alone leaves the access
    token usable for up to its full TTL, which is not what a user pressing
    "log out" on a shared machine expects.
    """
    if refresh_token:
        token_hash = tokens.hash_refresh_token(refresh_token)
        stored = (
            await session.execute(select(RefreshToken).where(RefreshToken.token_hash == token_hash))
        ).scalar_one_or_none()
        if stored is not None:
            await _revoke_family(session, stored.family_id)

    if access_jti and access_expires_at:
        await denylist.revoke(redis, jti=access_jti, expires_at=access_expires_at)

    await record_event(
        session,
        action=AuditAction.LOGOUT,
        resource_type="user",
        resource_id=str(actor.user_id) if actor.user_id else None,
        actor=actor,
        org_id=actor.org_id,
    )
