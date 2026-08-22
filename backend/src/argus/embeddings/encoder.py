"""Local sentence-transformers encoding, off the event loop.

Two hard rules, both about not blocking:

1. **The model is loaded once per process.** Construction reads several hundred
   megabytes from disk and builds a torch graph. Doing that per request would
   dominate every latency measurement in Phase 8.
2. **Encoding runs in a thread pool.** ``model.encode`` is synchronous, CPU-bound
   and holds the GIL for tens of milliseconds at a time. Calling it directly from
   an ``async def`` stalls every other request in the process -- the exact failure
   mode ADR 0002 named as the sharpest edge of an all-Python backend.

The thread pool is deliberately small. torch already parallelises the forward pass
across cores, so extra Python threads add contention rather than throughput.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

from argus.config import EmbeddingSettings
from argus.embeddings.cache import CacheStats, EmbeddingCache
from argus.errors import ConfigurationError
from argus.logging import get_logger

if TYPE_CHECKING:
    from redis.asyncio import Redis
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


@dataclass
class EmbeddingResult:
    """Vectors plus how they were obtained.

    ``cache`` travels with the vectors because Phase 4 records it on the trace
    span: a run served entirely from cache has a completely different cost and
    latency profile from one that computed everything, and a benchmark that
    cannot distinguish them is reporting fiction.
    """

    vectors: list[list[float]]
    model: str
    cache: CacheStats = field(default_factory=CacheStats)
    computed: int = 0
    encode_ms: float = 0.0

    @property
    def dimension(self) -> int:
        """Dimensionality of the returned vectors, or 0 if there are none."""
        return len(self.vectors[0]) if self.vectors else 0


@lru_cache(maxsize=2)
def _load_model(model_name: str, device: str) -> SentenceTransformer:
    """Load and cache a sentence-transformers model.

    Raises:
        ConfigurationError: if the model cannot be loaded.
    """
    from sentence_transformers import SentenceTransformer

    try:
        model: SentenceTransformer = SentenceTransformer(model_name, device=device)
    except Exception as exc:  # sentence-transformers raises many unrelated types
        raise ConfigurationError(
            f"Could not load embedding model {model_name!r} on {device!r}: {exc}",
            details={"model": model_name, "device": device},
        ) from exc
    logger.info("embedding_model_loaded", model=model_name, device=device)
    return model


class Encoder:
    """Encodes text to vectors, with caching and a thread pool."""

    def __init__(self, settings: EmbeddingSettings, cache: EmbeddingCache | None = None) -> None:
        self.settings = settings
        self.cache = cache
        self._executor = ThreadPoolExecutor(
            max_workers=settings.encode_threads,
            thread_name_prefix="argus-encode",
        )

    @property
    def model(self) -> SentenceTransformer:
        """The loaded model."""
        return _load_model(self.settings.model_name, self.settings.device)

    def dimension(self) -> int:
        """Vector width the model produces.

        Checked against the configured dimension at startup: a mismatch surfaces
        in Phase 3 as an opaque Qdrant upsert failure rather than as a clear
        configuration error.
        """
        model = self.model
        # sentence-transformers renamed this in 5.x and the old name warns.
        # Supporting both keeps the pinned range in pyproject.toml honest.
        if hasattr(model, "get_embedding_dimension"):
            return int(model.get_embedding_dimension() or 0)
        return int(model.get_sentence_embedding_dimension() or 0)

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        """Blocking encode. Only ever called inside the thread pool."""
        vectors = self.model.encode(
            texts,
            batch_size=self.settings.batch_size,
            normalize_embeddings=self.settings.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in vectors]

    async def encode(self, texts: list[str], *, use_cache: bool = True) -> EmbeddingResult:
        """Encode texts, serving what it can from cache.

        Only the misses are sent to the model, and they are encoded in one batch
        rather than one call per text -- batching is most of the throughput.
        """
        if not texts:
            return EmbeddingResult(vectors=[], model=self.settings.model_name)

        cached: dict[int, list[float]] = {}
        stats = CacheStats()
        if use_cache and self.cache is not None:
            cached, stats = await self.cache.get_many(texts)
        else:
            stats.misses = len(texts)

        pending = [(index, text) for index, text in enumerate(texts) if index not in cached]
        computed: list[list[float]] = []
        encode_ms = 0.0

        if pending:
            loop = asyncio.get_running_loop()
            started = loop.time()
            computed = await loop.run_in_executor(
                self._executor,
                self._encode_sync,
                [text for _index, text in pending],
            )
            encode_ms = (loop.time() - started) * 1000

            if use_cache and self.cache is not None:
                await self.cache.set_many(
                    [(text, vector) for (_i, text), vector in zip(pending, computed, strict=True)]
                )

        vectors: list[list[float]] = [[] for _ in texts]
        for index, vector in cached.items():
            vectors[index] = vector
        for (index, _text), vector in zip(pending, computed, strict=True):
            vectors[index] = vector

        return EmbeddingResult(
            vectors=vectors,
            model=self.settings.model_name,
            cache=stats,
            computed=len(pending),
            encode_ms=encode_ms,
        )

    async def encode_one(self, text: str, *, use_cache: bool = True) -> list[float]:
        """Encode a single string."""
        result = await self.encode([text], use_cache=use_cache)
        return result.vectors[0]

    def shutdown(self) -> None:
        """Release the thread pool."""
        self._executor.shutdown(wait=False)


def get_encoder(settings: EmbeddingSettings, redis: Redis | None = None) -> Encoder:
    """Build an encoder, with a Redis cache when one is available."""
    cache = (
        EmbeddingCache(
            redis,
            model=settings.model_name,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        if redis is not None
        else None
    )
    return Encoder(settings, cache=cache)
