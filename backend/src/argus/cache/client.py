"""Redis client construction and health probe.

Named ``client`` rather than ``redis`` so the module does not read as though it
shadows the third-party package it wraps.
"""

from __future__ import annotations

import time

from redis.asyncio import Redis
from redis.exceptions import RedisError

from argus.config import Settings
from argus.errors import CacheError


def create_redis(settings: Settings) -> Redis:
    """Build the process-wide Redis client.

    ``decode_responses`` is off: the embedding cache in Phase 3 stores packed
    float32 vectors, and decoding those as UTF-8 would corrupt them. Callers that
    want text decode explicitly.
    """
    cfg = settings.redis
    client: Redis = Redis.from_url(
        cfg.url,
        max_connections=cfg.max_connections,
        socket_timeout=cfg.socket_timeout_seconds,
        socket_connect_timeout=cfg.socket_connect_timeout_seconds,
        decode_responses=False,
        health_check_interval=30,
    )
    return client


async def ping(client: Redis) -> float:
    """Round-trip a PING and return the latency in milliseconds.

    Raises:
        CacheError: if Redis is unreachable or returns an error.
    """
    started = time.perf_counter()
    try:
        await client.ping()
    except (RedisError, OSError) as exc:
        raise CacheError(f"Redis health check failed: {exc}") from exc
    return (time.perf_counter() - started) * 1000
