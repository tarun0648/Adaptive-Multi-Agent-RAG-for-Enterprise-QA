"""BM25 keyword search over the same chunks Qdrant holds.

Dense retrieval fails in a specific, predictable way: it is bad at rare exact
tokens. An employee number, an error code, a policy reference like "HR-114" -- an
embedding model maps these to roughly nothing useful, while BM25 finds them
immediately. That complementarity is the entire argument for hybrid search, and
it is why this exists rather than relying on the vector store alone.

**On "rebuild incrementally".** ``rank_bm25`` has no incremental update API: a
``BM25Okapi`` is constructed from a corpus and is immutable. What is incremental
here is the *expensive* half -- tokenised documents are persisted per
organisation, so ingesting a document tokenises only the new chunks rather than
re-tokenising the corpus. The scorer object is then rebuilt from cached tokens,
which is O(N) but cheap, and memoised in-process against a version counter so
repeated searches between ingests do not rebuild at all. Calling this
"incremental" without that caveat would be overselling it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import ClassVar, cast

from rank_bm25 import BM25Okapi
from redis.asyncio import Redis
from redis.exceptions import RedisError

from argus.logging import get_logger
from argus.retrieval.fusion import ScoredId

logger = get_logger(__name__)

KEY_PREFIX = "argus:bm25"
_TOKEN = re.compile(r"[a-z0-9][a-z0-9'_-]*")

# A short, conventional English stopword list. Deliberately not exhaustive:
# BM25's IDF term already down-weights common words, and aggressive stopword
# removal destroys short queries ("who is on call") that are mostly stopwords.
_STOPWORD_SOURCE = (
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with from what when where which who "
    "whom how do does did can could should would have has had you your we our i"
)
STOPWORDS = frozenset(_STOPWORD_SOURCE.split(" "))


def tokenize(text: str) -> list[str]:
    """Lowercase, split on word characters, drop stopwords.

    Deliberately simple and shared by indexing and querying -- the two must
    tokenise identically or the index is unusable.
    """
    return [token for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS]


def _docs_key(org_id: int) -> str:
    return f"{KEY_PREFIX}:{org_id}:docs"


def _version_key(org_id: int) -> str:
    return f"{KEY_PREFIX}:{org_id}:version"


@dataclass
class _CachedIndex:
    version: int
    scorer: BM25Okapi
    chunk_ids: list[int]


class Bm25Index:
    """Per-organisation BM25 index, persisted in Redis."""

    # Process-local memo. Keyed by org and invalidated by a version counter that
    # every ingest increments, so a worker and an API process cannot serve from
    # stale indexes without noticing.
    _memo: ClassVar[dict[int, _CachedIndex]] = {}

    def __init__(self, redis: Redis, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.redis = redis
        self.k1 = k1
        self.b = b

    async def add(self, org_id: int, chunks: list[tuple[int, str]]) -> None:
        """Add or replace chunks in the index.

        Only the supplied chunks are tokenised; everything already indexed is
        left alone. Bumping the version invalidates every process's memo.
        """
        if not chunks:
            return
        payload = {str(chunk_id): json.dumps(tokenize(text)) for chunk_id, text in chunks}
        try:
            pipeline = self.redis.pipeline()
            pipeline.hset(_docs_key(org_id), mapping=payload)
            pipeline.incr(_version_key(org_id))
            await pipeline.execute()
        except (RedisError, OSError) as exc:
            logger.warning("bm25_index_write_failed", org_id=org_id, error=str(exc))

    async def remove_document_chunks(self, org_id: int, chunk_ids: list[int]) -> None:
        """Drop chunks from the index, e.g. when a document is re-ingested."""
        if not chunk_ids:
            return
        try:
            pipeline = self.redis.pipeline()
            pipeline.hdel(_docs_key(org_id), *[str(cid) for cid in chunk_ids])
            pipeline.incr(_version_key(org_id))
            await pipeline.execute()
        except (RedisError, OSError) as exc:
            logger.warning("bm25_index_delete_failed", org_id=org_id, error=str(exc))

    async def _version(self, org_id: int) -> int:
        try:
            raw = await self.redis.get(_version_key(org_id))
        except (RedisError, OSError):
            return -1
        return int(raw) if raw else 0

    async def _load(self, org_id: int) -> _CachedIndex | None:
        """Build (or reuse) the scorer for an organisation."""
        version = await self._version(org_id)
        cached = self._memo.get(org_id)
        if cached is not None and cached.version == version and version >= 0:
            return cached

        try:
            # redis-py shares one class between sync and async, so hgetall is
            # typed as `Awaitable[dict] | dict`. The async client always returns
            # the awaitable; the cast states that rather than branching on it.
            pending = cast("Awaitable[dict[bytes, bytes]]", self.redis.hgetall(_docs_key(org_id)))
            raw = await pending
        except (RedisError, OSError) as exc:
            logger.warning("bm25_index_read_failed", org_id=org_id, error=str(exc))
            return None
        if not raw:
            return None

        chunk_ids: list[int] = []
        corpus: list[list[str]] = []
        for key, value in raw.items():
            chunk_ids.append(int(key))
            corpus.append(json.loads(value))

        # Stable order so identical corpora produce identical rankings between
        # runs; Redis hash iteration order is not guaranteed.
        order = sorted(range(len(chunk_ids)), key=lambda i: chunk_ids[i])
        chunk_ids = [chunk_ids[i] for i in order]
        corpus = [corpus[i] for i in order]

        index = _CachedIndex(
            version=version,
            scorer=BM25Okapi(corpus, k1=self.k1, b=self.b),
            chunk_ids=chunk_ids,
        )
        self._memo[org_id] = index
        return index

    async def search(
        self,
        org_id: int,
        query: str,
        *,
        limit: int,
        allowed_chunk_ids: set[int] | None = None,
    ) -> list[ScoredId]:
        """Score the corpus against ``query``.

        ``allowed_chunk_ids`` is the access-control filter. Unlike Qdrant, BM25
        has no server-side filtering, so restriction happens here -- **before**
        the results are truncated to ``limit``, so a caller never loses slots to
        chunks they were never allowed to see.
        """
        index = await self._load(org_id)
        if index is None:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = index.scorer.get_scores(tokens)
        scored = [
            ScoredId(chunk_id=chunk_id, score=float(score))
            for chunk_id, score in zip(index.chunk_ids, scores, strict=True)
            if score > 0.0 and (allowed_chunk_ids is None or chunk_id in allowed_chunk_ids)
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[:limit]

    @classmethod
    def clear_memo(cls) -> None:
        """Drop the process-local memo. Used by tests."""
        cls._memo.clear()
