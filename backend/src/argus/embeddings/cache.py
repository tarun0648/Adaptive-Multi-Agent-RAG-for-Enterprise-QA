"""Redis-backed embedding cache.

Embeddings are a pure function of (model, text): the same string through the same
model produces the same vector, forever. That makes them unusually safe to cache
-- there is no invalidation problem, only an eviction one -- and unusually
valuable to cache, because encoding on CPU is the slowest step in ingestion.

Vectors are stored as raw little-endian float32 rather than JSON. A 384-dimension
vector is 1536 bytes packed and roughly 8KB as JSON text, and the pack/unpack is
faster than parsing. This is why the Redis client is configured with
``decode_responses=False``: decoding these bytes as UTF-8 would corrupt them.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

from redis.asyncio import Redis
from redis.exceptions import RedisError

from argus.logging import get_logger

logger = get_logger(__name__)

KEY_PREFIX = "argus:emb"
_FLOAT_SIZE = 4


def cache_key(model: str, text: str) -> str:
    """Cache key for one text under one model.

    The model is part of the key, not just the text: two models produce different
    vectors of possibly different dimensions for the same string, and serving one
    where the other is expected corrupts the index silently.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{KEY_PREFIX}:{model}:{digest}"


def pack(vector: list[float]) -> bytes:
    """Pack a vector as little-endian float32."""
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack(blob: bytes) -> list[float]:
    """Unpack a little-endian float32 vector."""
    count = len(blob) // _FLOAT_SIZE
    return list(struct.unpack(f"<{count}f", blob))


@dataclass
class CacheStats:
    """Hits and misses for one batch.

    Carried out to the caller rather than only logged, because Phase 4 attaches
    these to the trace span for the embedding call -- a run whose embeddings all
    came from cache has a very different cost and latency profile from one that
    computed them, and a benchmark that cannot tell the two apart is misleading.
    """

    hits: int = 0
    misses: int = 0
    errors: int = 0
    hit_keys: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Number of texts looked up."""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction served from cache, or 0.0 for an empty batch."""
        return self.hits / self.total if self.total else 0.0


class EmbeddingCache:
    """Get and set embedding vectors in Redis.

    Every operation degrades to a miss when Redis is unavailable. A cache that
    takes the system down when it is unreachable is not a cache, and an embedding
    that cannot be fetched can always be recomputed -- slowly, but correctly.
    """

    def __init__(self, redis: Redis, *, model: str, ttl_seconds: int) -> None:
        self.redis = redis
        self.model = model
        self.ttl_seconds = ttl_seconds

    async def get_many(self, texts: list[str]) -> tuple[dict[int, list[float]], CacheStats]:
        """Look up many texts at once, returning hits by index."""
        stats = CacheStats()
        if not texts:
            return {}, stats

        keys = [cache_key(self.model, text) for text in texts]
        try:
            raw = await self.redis.mget(keys)
        except (RedisError, OSError) as exc:
            logger.warning("embedding_cache_unavailable", error=str(exc), operation="get")
            stats.errors = 1
            stats.misses = len(texts)
            return {}, stats

        found: dict[int, list[float]] = {}
        for index, blob in enumerate(raw):
            if blob:
                found[index] = unpack(blob)
                stats.hits += 1
                stats.hit_keys.append(keys[index])
            else:
                stats.misses += 1
        return found, stats

    async def set_many(self, pairs: list[tuple[str, list[float]]]) -> None:
        """Store computed vectors."""
        if not pairs:
            return
        try:
            pipeline = self.redis.pipeline()
            for text, vector in pairs:
                pipeline.set(cache_key(self.model, text), pack(vector), ex=self.ttl_seconds)
            await pipeline.execute()
        except (RedisError, OSError) as exc:
            logger.warning("embedding_cache_unavailable", error=str(exc), operation="set")
