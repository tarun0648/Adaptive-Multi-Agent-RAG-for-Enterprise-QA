"""The retrieval pipeline.

Order of operations, and why each step sits where it does::

    resolve access  ->  transform query  ->  embed  ->  dense + BM25 (parallel)
                    ->  fuse  ->  rerank  ->  hydrate  ->  expand

**Access resolution comes first and short-circuits.** A caller with no grants
never reaches the vector store at all. Everything after this point operates on a
candidate set that is already restricted, which is what makes "a user cannot
retrieve a chunk they lack permission for" true at any ``k`` rather than true for
small ``k``.

**Dense and BM25 run concurrently.** They are independent, one is network-bound
and the other CPU-bound, and running them in series would add their latencies.

**Hydration happens after fusion, not before.** Only the survivors need their
text loaded from MySQL. Fetching text for the whole candidate pool would multiply
the database work by the pool size for rows that are about to be discarded.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from argus.config import Settings
from argus.db.models.document import Document, DocumentChunk, DocumentTag
from argus.db.models.user import User
from argus.embeddings.encoder import Encoder
from argus.llm.base import LLMProvider
from argus.logging import get_logger
from argus.permissions.scope import AccessScope, resolve_document_access
from argus.retrieval import dense as dense_search
from argus.retrieval import rerank as rerank_module
from argus.retrieval import transform
from argus.retrieval.bm25 import Bm25Index
from argus.retrieval.filters import describe, to_qdrant_filter
from argus.retrieval.fusion import FusedResult, ScoredId, fuse
from argus.retrieval.models import (
    AppliedFilter,
    ChunkScores,
    FusionMethod,
    RetrievalResult,
    RetrievalStage,
    RetrievedChunk,
    StageTiming,
)
from argus.vectorstore.collections import collection_name

logger = get_logger(__name__)


@dataclass
class RetrievalOverrides:
    """Per-call overrides of the configured retrieval behaviour.

    Every field is an experiment variable in Phase 8's sweep. They live here
    rather than as function arguments so a benchmark can build one object per
    configuration and pass it through unchanged.
    """

    top_k: int | None = None
    candidate_pool_size: int | None = None
    fusion_method: FusionMethod | None = None
    rerank_enabled: bool | None = None
    hybrid_alpha: float | None = None
    hyde_enabled: bool | None = None
    multi_query_enabled: bool | None = None
    small_to_big_enabled: bool | None = None


class RetrievalService:
    """Runs the retrieval pipeline for one caller."""

    def __init__(
        self,
        *,
        settings: Settings,
        session: AsyncSession,
        qdrant: AsyncQdrantClient,
        redis: Redis,
        encoder: Encoder,
        llm: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self.qdrant = qdrant
        self.redis = redis
        self.encoder = encoder
        self.llm = llm
        self.bm25 = Bm25Index(
            redis,
            k1=settings.retrieval.bm25_k1,
            b=settings.retrieval.bm25_b,
        )

    async def retrieve(
        self,
        query: str,
        *,
        user: User,
        overrides: RetrievalOverrides | None = None,
    ) -> RetrievalResult:
        """Run the full pipeline and return everything it produced."""
        opts = overrides or RetrievalOverrides()
        config = self.settings.retrieval
        started = time.perf_counter()
        timings: list[StageTiming] = []

        top_k = opts.top_k if opts.top_k is not None else config.top_k
        pool = (
            opts.candidate_pool_size
            if opts.candidate_pool_size is not None
            else config.candidate_pool_size
        )
        method = opts.fusion_method or FusionMethod(config.fusion_method)
        do_rerank = (
            opts.rerank_enabled if opts.rerank_enabled is not None else config.rerank_enabled
        )
        alpha = opts.hybrid_alpha if opts.hybrid_alpha is not None else config.hybrid_alpha

        scope = await resolve_document_access(self.session, user)
        applied = describe(scope)
        query_filter = to_qdrant_filter(scope)

        if query_filter is None:
            # No grants at all. Returning early is not an optimisation: running a
            # search with no filter here would return the whole tenant.
            logger.info("retrieval_denied_empty_scope", user_id=user.id, org_id=user.org_id)
            return RetrievalResult(
                query=query,
                applied_filter=applied,
                fusion_method=method,
                searched_queries=[query],
                total_ms=(time.perf_counter() - started) * 1000,
            )

        queries = await self._transform(query, opts, timings)
        vectors, cache_hits, cache_misses = await self._embed(queries, timings)

        dense_hits, keyword_hits = await self._search(
            queries=queries,
            vectors=vectors,
            scope=scope,
            org_id=user.org_id,
            pool=pool,
            timings=timings,
        )

        fusion_started = time.perf_counter()
        fused = fuse(
            dense_hits,
            keyword_hits,
            method=method,
            rrf_k=config.rrf_k,
            alpha=alpha,
        )[:pool]
        timings.append(
            StageTiming(
                stage=RetrievalStage.FUSION,
                duration_ms=(time.perf_counter() - fusion_started) * 1000,
                candidates_in=len(dense_hits) + len(keyword_hits),
                candidates_out=len(fused),
            )
        )

        chunks = await self._hydrate(fused, org_id=user.org_id)

        if do_rerank and chunks:
            chunks = await self._rerank(query, chunks, top_n=top_k, timings=timings)
        else:
            chunks = chunks[:top_k]

        small_to_big = (
            opts.small_to_big_enabled
            if opts.small_to_big_enabled is not None
            else config.small_to_big_enabled
        )
        if small_to_big and chunks:
            chunks = await self._expand_to_parents(chunks, timings=timings)

        embed_timing = next(
            (t for t in timings if t.stage is RetrievalStage.EMBED),
            None,
        )
        if embed_timing is not None:
            embed_timing.cache_hits = cache_hits
            embed_timing.cache_misses = cache_misses

        return RetrievalResult(
            query=query,
            chunks=chunks,
            fusion_method=method,
            applied_filter=applied,
            timings=timings,
            searched_queries=queries,
            reranked=bool(do_rerank and chunks),
            total_ms=(time.perf_counter() - started) * 1000,
        )

    # -- stages ------------------------------------------------------------

    async def _transform(
        self,
        query: str,
        opts: RetrievalOverrides,
        timings: list[StageTiming],
    ) -> list[str]:
        config = self.settings.retrieval
        use_hyde = opts.hyde_enabled if opts.hyde_enabled is not None else config.hyde_enabled
        use_multi = (
            opts.multi_query_enabled
            if opts.multi_query_enabled is not None
            else config.multi_query_enabled
        )
        if not (use_hyde or use_multi) or self.llm is None:
            return [query]

        started = time.perf_counter()
        queries = [query]
        if use_multi:
            queries = await transform.expand_queries(
                query,
                provider=self.llm,
                model=self.settings.llm.fast_model,
                settings=config,
            )
        if use_hyde:
            hypothetical = await transform.hypothetical_document(
                query,
                provider=self.llm,
                model=self.settings.llm.fast_model,
            )
            if hypothetical not in queries:
                queries.append(hypothetical)

        timings.append(
            StageTiming(
                stage=RetrievalStage.QUERY_TRANSFORM,
                duration_ms=(time.perf_counter() - started) * 1000,
                candidates_out=len(queries),
            )
        )
        return queries

    async def _embed(
        self,
        queries: list[str],
        timings: list[StageTiming],
    ) -> tuple[list[list[float]], int, int]:
        started = time.perf_counter()
        result = await self.encoder.encode(queries)
        timings.append(
            StageTiming(
                stage=RetrievalStage.EMBED,
                duration_ms=(time.perf_counter() - started) * 1000,
                candidates_in=len(queries),
                candidates_out=len(result.vectors),
                cache_hits=result.cache.hits,
                cache_misses=result.cache.misses,
            )
        )
        return result.vectors, result.cache.hits, result.cache.misses

    async def _search(
        self,
        *,
        queries: list[str],
        vectors: list[list[float]],
        scope: AccessScope,
        org_id: int,
        pool: int,
        timings: list[StageTiming],
    ) -> tuple[list[ScoredId], list[ScoredId]]:
        """Run dense and keyword search concurrently."""
        query_filter = to_qdrant_filter(scope)
        assert query_filter is not None  # noqa: S101 - caller short-circuits empty scopes
        collection = collection_name(self.settings, org_id)

        allowed = await self._allowed_chunk_ids(scope, org_id)

        dense_started = time.perf_counter()

        async def run_dense() -> list[ScoredId]:
            merged: dict[int, float] = {}
            for vector in vectors:
                for hit in await dense_search.search(
                    self.qdrant,
                    collection=collection,
                    vector=vector,
                    query_filter=query_filter,
                    limit=pool,
                ):
                    # Several rewrites can surface the same chunk; keep its best
                    # score rather than letting duplicates inflate the pool.
                    merged[hit.chunk_id] = max(merged.get(hit.chunk_id, hit.score), hit.score)
            ranked = [ScoredId(chunk_id=cid, score=s) for cid, s in merged.items()]
            ranked.sort(key=lambda item: (-item.score, item.chunk_id))
            return ranked[:pool]

        async def run_bm25() -> list[ScoredId]:
            merged: dict[int, float] = {}
            for text in queries:
                for hit in await self.bm25.search(
                    org_id, text, limit=pool, allowed_chunk_ids=allowed
                ):
                    merged[hit.chunk_id] = max(merged.get(hit.chunk_id, hit.score), hit.score)
            ranked = [ScoredId(chunk_id=cid, score=s) for cid, s in merged.items()]
            ranked.sort(key=lambda item: (-item.score, item.chunk_id))
            return ranked[:pool]

        dense_hits, keyword_hits = await asyncio.gather(run_dense(), run_bm25())
        elapsed = (time.perf_counter() - dense_started) * 1000

        timings.append(
            StageTiming(
                stage=RetrievalStage.DENSE,
                duration_ms=elapsed,
                candidates_out=len(dense_hits),
            )
        )
        timings.append(
            StageTiming(
                stage=RetrievalStage.BM25,
                duration_ms=elapsed,
                candidates_out=len(keyword_hits),
            )
        )
        return dense_hits, keyword_hits

    async def _allowed_chunk_ids(self, scope: AccessScope, org_id: int) -> set[int] | None:
        """Chunk ids BM25 may return, or ``None`` for an org-wide grant.

        Qdrant filters server-side; ``rank_bm25`` has no such facility, so the
        restriction has to be computed here and applied before truncation.
        """
        if scope.all_documents:
            return None

        statement = select(DocumentChunk.id).where(DocumentChunk.org_id == org_id)
        conditions = []
        if scope.document_ids:
            conditions.append(DocumentChunk.document_id.in_(scope.document_ids))
        if scope.tags:
            tagged = select(DocumentTag.document_id).where(
                DocumentTag.org_id == org_id,
                DocumentTag.tag.in_(scope.tags),
            )
            conditions.append(DocumentChunk.document_id.in_(tagged))
        if not conditions:
            return set()

        rows = await self.session.execute(statement.where(or_(*conditions)))
        return set(rows.scalars().all())

    async def _hydrate(self, fused: list[FusedResult], *, org_id: int) -> list[RetrievedChunk]:
        """Load text and citation metadata for the surviving candidates."""
        if not fused:
            return []

        chunk_ids = [item.chunk_id for item in fused]
        rows = (
            await self.session.execute(
                select(DocumentChunk, Document.filename)
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(DocumentChunk.id.in_(chunk_ids), DocumentChunk.org_id == org_id)
            )
        ).all()
        by_id = {row[0].id: (row[0], row[1]) for row in rows}

        tag_rows = (
            await self.session.execute(
                select(DocumentTag.document_id, DocumentTag.tag).where(
                    DocumentTag.document_id.in_({c.document_id for c, _f in by_id.values()})
                )
            )
        ).all()
        tags_by_document: dict[int, list[str]] = {}
        for document_id, tag in tag_rows:
            tags_by_document.setdefault(document_id, []).append(tag)

        results: list[RetrievedChunk] = []
        for rank, item in enumerate(fused, start=1):
            found = by_id.get(item.chunk_id)
            if found is None:
                # Qdrant knows about a chunk MySQL does not. Possible mid-reingest;
                # skipping is correct and the count is worth noticing.
                logger.warning("retrieved_chunk_missing_in_database", chunk_id=item.chunk_id)
                continue
            chunk, filename = found
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    org_id=chunk.org_id,
                    text=chunk.text,
                    ordinal=chunk.ordinal,
                    page_number=chunk.page_number,
                    heading=chunk.section_heading,
                    tags=sorted(tags_by_document.get(chunk.document_id, [])),
                    document_filename=filename,
                    scores=ChunkScores(
                        dense=item.dense_score,
                        dense_rank=item.dense_rank,
                        bm25=item.bm25_score,
                        bm25_rank=item.bm25_rank,
                        fused=item.fused_score,
                        fused_rank=rank,
                    ),
                )
            )
        return results

    async def _rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int,
        timings: list[StageTiming],
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        # The cross-encoder is shown the same text the bi-encoder indexed:
        # section heading plus body. Scoring the bare chunk text instead would
        # judge a passage without the context the dense retriever had, which is
        # an asymmetry that makes the two stages disagree for no good reason.
        scored = await rerank_module.rerank(
            query,
            [(chunk.chunk_id, _rerank_text(chunk)) for chunk in chunks],
            model_name=self.settings.retrieval.rerank_model,
            device=self.settings.embeddings.device,
            top_n=top_n,
        )
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        reordered: list[RetrievedChunk] = []
        for chunk_id, score in scored:
            chunk = by_id[chunk_id]
            chunk.scores.rerank = score
            reordered.append(chunk)

        timings.append(
            StageTiming(
                stage=RetrievalStage.RERANK,
                duration_ms=(time.perf_counter() - started) * 1000,
                candidates_in=len(chunks),
                candidates_out=len(reordered),
            )
        )
        return reordered

    async def _expand_to_parents(
        self,
        chunks: list[RetrievedChunk],
        *,
        timings: list[StageTiming],
    ) -> list[RetrievedChunk]:
        """Small-to-big: keep the ranking, widen the text to the parent chunk.

        Retrieval precision comes from small chunks; answer quality comes from
        enough surrounding context to be unambiguous. Ranking on the child and
        returning the parent gets both.
        """
        started = time.perf_counter()
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        links: dict[int, int | None] = dict(
            (
                await self.session.execute(
                    select(DocumentChunk.id, DocumentChunk.parent_chunk_id).where(
                        DocumentChunk.id.in_(chunk_ids)
                    )
                )
            ).all()  # type: ignore[arg-type]
        )
        parent_ids = {parent for parent in links.values() if parent is not None}
        if not parent_ids:
            return chunks

        parents = {
            row.id: row
            for row in (
                await self.session.execute(
                    select(DocumentChunk).where(DocumentChunk.id.in_(parent_ids))
                )
            )
            .scalars()
            .all()
        }

        for chunk in chunks:
            parent_id = links.get(chunk.chunk_id)
            parent = parents.get(parent_id) if parent_id is not None else None
            if parent is not None:
                chunk.text = parent.text
                chunk.expanded_from_parent = True

        timings.append(
            StageTiming(
                stage=RetrievalStage.EXPAND,
                duration_ms=(time.perf_counter() - started) * 1000,
                candidates_in=len(chunks),
                candidates_out=len(chunks),
            )
        )
        return chunks


def _rerank_text(chunk: RetrievedChunk) -> str:
    """Text handed to the cross-encoder: heading plus body, matching indexing."""
    if chunk.heading and not chunk.text.startswith(chunk.heading):
        return f"{chunk.heading}\n\n{chunk.text}"
    return chunk.text


__all__ = ["AppliedFilter", "RetrievalOverrides", "RetrievalService"]
