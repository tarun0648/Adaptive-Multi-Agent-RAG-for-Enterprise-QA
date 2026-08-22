"""Token issue and verification.

Two token types with deliberately different mechanisms:

**Access tokens are JWTs.** Short-lived and stateless, so the hot path -- every
authenticated request -- verifies a signature instead of hitting the database.

**Refresh tokens are opaque random strings, stored hashed.** Not JWTs, and the
reason matters: a JWT is self-validating, which is precisely the property you do
not want in a long-lived credential. Revoking one before its expiry means
consulting a store anyway, at which point the JWT machinery has bought nothing
and cost you a token that is valid for fourteen days if it leaks. An opaque token
that only means something because a row exists is revocable by deleting the row.

Only a SHA-256 of the refresh token is stored. It is 48 bytes of CSPRNG output,
so it has no low-entropy structure to attack and a slow KDF would only add
latency to every refresh.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from pydantic import BaseModel, Field

from argus.config import AuthSettings
from argus.db.enums import Role
from argus.errors import AuthenticationError

REFRESH_TOKEN_BYTES = 48


class TokenClaims(BaseModel):
    """Verified claims from an access token."""

    sub: str
    org_id: int
    role: Role
    jti: str
    token_type: Literal["access"] = Field(alias="typ")
    issued_at: int = Field(alias="iat")
    expires_at: int = Field(alias="exp")

    model_config = {"populate_by_name": True}

    @property
    def user_id(self) -> int:
        """The authenticated user's id."""
        return int(self.sub)


@dataclass(frozen=True)
class IssuedAccessToken:
    """A freshly minted access token and the metadata needed to revoke it."""

    token: str
    jti: str
    expires_at: datetime


@dataclass(frozen=True)
class IssuedRefreshToken:
    """A freshly minted refresh token: plaintext for the client, hash for us."""

    token: str
    token_hash: str
    expires_at: datetime
    family_id: str


def issue_access_token(
    *,
    user_id: int,
    org_id: int,
    role: Role,
    settings: AuthSettings,
    now: datetime | None = None,
) -> IssuedAccessToken:
    """Mint a signed access token.

    ``org_id`` and ``role`` ride in the token so authorization for a plain read
    needs no database round trip. The tradeoff is real and bounded: a role change
    takes effect only after the access token expires, which is why the TTL is
    fifteen minutes rather than hours. Deactivating an account is *not* left to
    expiry -- that path revokes the refresh family and denylists the jti.
    """
    issued = now or datetime.now(UTC)
    expires = issued + timedelta(seconds=settings.access_token_ttl_seconds)
    jti = str(uuid.uuid4())
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "org_id": org_id,
        "role": role.value,
        "jti": jti,
        "typ": "access",
        "iat": int(issued.timestamp()),
        "exp": int(expires.timestamp()),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
    }
    token = jwt.encode(
        payload,
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return IssuedAccessToken(token=token, jti=jti, expires_at=expires)


def decode_access_token(token: str, settings: AuthSettings) -> TokenClaims:
    """Verify and decode an access token.

    The algorithm is pinned to the single configured value. Passing the list of
    everything PyJWT supports is the classic JWT vulnerability: an attacker
    re-signs the token with ``alg: none``, or with HMAC using the public key as
    the secret, and the library obligingly accepts it.

    Raises:
        AuthenticationError: if the token is expired, malformed, signed with the
            wrong key or algorithm, or is not an access token.
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["exp", "iat", "sub", "jti", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Access token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        # Covers bad signature, wrong algorithm, wrong audience/issuer and
        # malformed input. All are "this token is not acceptable" and are
        # reported identically so the response reveals nothing about which.
        raise AuthenticationError("Access token is invalid.") from exc

    if payload.get("typ") != "access":
        # Without this a refresh token could be presented as an access token.
        raise AuthenticationError("Access token is invalid.")

    try:
        return TokenClaims.model_validate(payload)
    except ValueError as exc:
        raise AuthenticationError("Access token is invalid.") from exc


def hash_refresh_token(token: str) -> str:
    """SHA-256 hex digest of a refresh token, as stored in the database."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_refresh_token(
    *,
    settings: AuthSettings,
    family_id: str | None = None,
    now: datetime | None = None,
) -> IssuedRefreshToken:
    """Mint an opaque refresh token.

    ``family_id`` is carried across rotations. All tokens descended from one
    login share it, so detecting reuse of any of them can revoke the whole chain.
    """
    issued = now or datetime.now(UTC)
    token = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)
    return IssuedRefreshToken(
        token=token,
        token_hash=hash_refresh_token(token),
        expires_at=issued + timedelta(seconds=settings.refresh_token_ttl_seconds),
        family_id=family_id or str(uuid.uuid4()),
    )
