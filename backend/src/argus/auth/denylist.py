"""Redis denylist for access tokens revoked before they expire.

Access tokens are stateless, so logging out cannot invalidate one by deleting a
row. The denylist closes that window: a revoked token's ``jti`` is stored with a
TTL equal to the token's remaining life, so the entry disappears exactly when the
token would have expired anyway and the key space stays bounded.

Fail-closed here, unlike the login rate limiter. If Redis is unavailable we
cannot prove a token has *not* been revoked, and the safe reading of "I don't
know" for a revocation check is to reject.
"""

from __future__ import annotations

from datetime import UTC, datetime

from redis.asyncio import Redis
from redis.exceptions import RedisError

from argus.errors import CacheError

KEY_PREFIX = "argus:denylist:jti"


def _key(jti: str) -> str:
    return f"{KEY_PREFIX}:{jti}"


async def revoke(redis: Redis, *, jti: str, expires_at: datetime) -> None:
    """Deny a token id until its natural expiry."""
    ttl = int((expires_at - datetime.now(UTC)).total_seconds())
    if ttl <= 0:
        # Already expired; the signature check will reject it anyway.
        return
    try:
        await redis.set(_key(jti), b"1", ex=ttl)
    except (RedisError, OSError) as exc:
        raise CacheError(f"Could not revoke token: {exc}") from exc


async def is_revoked(redis: Redis, jti: str) -> bool:
    """Whether this token id has been revoked.

    Raises:
        CacheError: if Redis is unreachable. Callers must treat this as a
            failure to authenticate rather than as "not revoked".
    """
    try:
        count: int = await redis.exists(_key(jti))
        return count > 0
    except (RedisError, OSError) as exc:
        raise CacheError(f"Could not check token revocation: {exc}") from exc
