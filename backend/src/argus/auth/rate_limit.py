"""Redis-backed fixed-window rate limiting for the login endpoint.

A fixed window rather than a sliding log: the window is five minutes and the
limit is single digits, so the classic fixed-window flaw (up to 2x the limit
across a boundary) permits ten attempts instead of five. That is irrelevant
against password guessing, and it costs one INCR instead of a sorted set per
attempt.

Failing open is deliberate. If Redis is down the choice is between refusing all
logins and accepting unthrottled ones; locking every user out of the product
because a cache is unavailable is the worse outage, and Phase 10's chaos suite
asserts this behaviour explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

from argus.config import AuthSettings
from argus.logging import get_logger

logger = get_logger(__name__)

KEY_PREFIX = "argus:ratelimit:login"


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a rate limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: int


async def _bump(redis: Redis, key: str, window_seconds: int) -> int:
    """Increment a counter, setting its expiry on first use. Returns the count."""
    pipeline = redis.pipeline()
    pipeline.incr(key)
    # NX so a burst of attempts cannot keep pushing the expiry out and turn a
    # fixed window into a permanent lockout.
    pipeline.expire(key, window_seconds, nx=True)
    results = await pipeline.execute()
    return int(results[0])


async def check_login_rate_limit(
    redis: Redis,
    *,
    identity: str,
    ip_address: str,
    settings: AuthSettings,
) -> RateLimitDecision:
    """Count this login attempt against both the identity and the IP budget.

    Two independent counters because they stop different attacks: the identity
    counter stops guessing one account's password, and the IP counter stops
    spraying one common password across many accounts, which the identity
    counter alone would never see.
    """
    window = settings.login_rate_limit_window_seconds
    identity_key = f"{KEY_PREFIX}:identity:{identity.lower()}"
    ip_key = f"{KEY_PREFIX}:ip:{ip_address}"

    try:
        identity_count = await _bump(redis, identity_key, window)
        ip_count = await _bump(redis, ip_key, window)
    except (RedisError, OSError) as exc:
        logger.warning("login_rate_limit_unavailable", error=str(exc))
        return RateLimitDecision(allowed=True, remaining=-1, retry_after_seconds=0)

    identity_remaining = settings.login_max_attempts_per_identity - identity_count
    ip_remaining = settings.login_max_attempts_per_ip - ip_count
    remaining = min(identity_remaining, ip_remaining)

    return RateLimitDecision(
        allowed=remaining >= 0,
        remaining=max(remaining, 0),
        retry_after_seconds=window if remaining < 0 else 0,
    )


async def clear_login_rate_limit(redis: Redis, *, identity: str, ip_address: str) -> None:
    """Reset both counters after a successful login.

    A user who eventually types the right password should not stay throttled;
    only failures should accumulate toward a lockout.
    """
    try:
        await redis.delete(
            f"{KEY_PREFIX}:identity:{identity.lower()}",
            f"{KEY_PREFIX}:ip:{ip_address}",
        )
    except (RedisError, OSError) as exc:
        logger.warning("login_rate_limit_clear_failed", error=str(exc))
