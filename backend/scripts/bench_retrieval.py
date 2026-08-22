"""Retrieval-only benchmark.

Retrieval is measured on its own, before any agent exists, because agent quality
is bounded by retrieval quality: if the passage that answers a question is never
in the context, no amount of reasoning recovers it. Tuning the two together makes
it impossible to attribute an improvement to either.

**What the numbers mean, and what they do not.** These are Recall@k, Precision@k,
MRR and nDCG@10 over a 24-question development set that this project constructed
and validated itself. They are for choosing a retrieval configuration. They are
**not** the Phase 8 research results -- that benchmark has unanswerable questions,
human-verified ground truth and a calibrated judge, and it measures architectures
rather than retrievers. Nothing here belongs in the README's results table.

**Relevance is judged by page.** A retrieved chunk counts as relevant if it comes
from a page the item is labelled with. Chunk ids would be useless: the sweep
varies ``chunk_size``, which changes both the number of chunks and their ids, so
a chunk-id label would be valid for exactly one configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import pathlib
import statistics
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import cast

from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from argus.config import Settings, get_settings
from argus.db.engine import create_engine, create_session_factory
from argus.db.enums import DocumentStatus, Role
from argus.db.models.document import Document, DocumentTag
from argus.db.models.organization import Organization
from argus.db.models.user import User
from argus.embeddings.encoder import Encoder, get_encoder
from argus.ingestion.pipeline import IngestionPipeline, content_hash
from argus.logging import configure_logging, get_logger
from argus.retrieval.bm25 import Bm25Index
from argus.retrieval.models import FusionMethod
from argus.retrieval.service import RetrievalOverrides, RetrievalService
from argus.vectorstore.client import create_qdrant_client
from argus.vectorstore.collections import collection_name

logger = get_logger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets" / "retrieval_dev_v1.jsonl"
CORPUS = ROOT / "datasets" / "corpus"
DEFAULT_OUTPUT = ROOT / "datasets" / "bench_retrieval_results.json"

BENCH_ORG_SLUG = "retrieval-bench"


@dataclass(frozen=True)
class Configuration:
    """One retrieval configuration under test."""

    name: str
    fusion: FusionMethod
    rerank: bool
    alpha: float = 0.5

    def overrides(self, top_k: int, pool: int) -> RetrievalOverrides:
        """Turn this configuration into per-call overrides."""
        return RetrievalOverrides(
            top_k=top_k,
            candidate_pool_size=pool,
            fusion_method=self.fusion,
            rerank_enabled=self.rerank,
            hybrid_alpha=self.alpha,
        )


CONFIGURATIONS = [
    Configuration("dense_only", FusionMethod.DENSE_ONLY, rerank=False),
    Configuration("bm25_only", FusionMethod.BM25_ONLY, rerank=False),
    Configuration("hybrid_rrf", FusionMethod.RRF, rerank=False),
    Configuration("hybrid_weighted", FusionMethod.WEIGHTED, rerank=False, alpha=0.5),
    Configuration("dense_only+rerank", FusionMethod.DENSE_ONLY, rerank=True),
    Configuration("bm25_only+rerank", FusionMethod.BM25_ONLY, rerank=True),
    Configuration("hybrid_rrf+rerank", FusionMethod.RRF, rerank=True),
    Configuration("hybrid_weighted+rerank", FusionMethod.WEIGHTED, rerank=True, alpha=0.5),
]


@dataclass
class QueryOutcome:
    """What one configuration achieved on one query."""

    query_id: str
    question: str
    category: str
    relevant_pages: list[int]
    retrieved_pages: list[int | None]
    first_relevant_rank: int | None
    latency_ms: float


@dataclass
class ConfigurationResult:
    """Aggregate metrics for one configuration."""

    name: str
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_10: float = 0.0
    hit_rate: float = 0.0
    median_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    queries: list[QueryOutcome] = field(default_factory=list)


# -- metrics ----------------------------------------------------------------


def unique_pages(retrieved: list[int | None]) -> list[int | None]:
    """Collapse a chunk ranking to a page ranking, keeping first occurrence.

    Relevance here is defined at page level, so several chunks from the same page
    are one relevant item, not several. Skipping this was a real bug: DCG counted
    each duplicate chunk as a fresh relevant result and nDCG came out above 1.0
    on 11 of 24 queries -- an impossible value that made the whole comparison
    meaningless while looking entirely plausible in a table.
    """
    seen: set[int | None] = set()
    ordered: list[int | None] = []
    for page in retrieved:
        if page not in seen:
            seen.add(page)
            ordered.append(page)
    return ordered


def recall_at_k(relevant: set[int], retrieved: list[int | None], k: int) -> float:
    """Fraction of relevant pages that appear in the top k.

    Page-level, so a page that produced three retrieved chunks counts once --
    otherwise a configuration that returns many chunks from one page would score
    as though it had found many relevant pages.
    """
    if not relevant:
        return 0.0
    found = {page for page in retrieved[:k] if page in relevant}
    return len(found) / len(relevant)


def precision_at_k(relevant: set[int], retrieved: list[int | None], k: int) -> float:
    """Fraction of the top k *chunks* that come from a relevant page.

    Deliberately chunk-level, unlike recall and nDCG. This is the number that
    says how much of the context handed to the model is on-topic, and for that
    question a second chunk from the same relevant page genuinely is a second
    useful slot. Note the ceiling: most items here have one or two relevant
    pages, so precision@5 cannot exceed roughly 0.4 by construction.
    """
    window = retrieved[:k]
    if not window:
        return 0.0
    return sum(1 for page in window if page in relevant) / len(window)


def reciprocal_rank(relevant: set[int], retrieved: list[int | None]) -> float:
    """1 / rank of the first relevant result, or 0 if there is none.

    Unaffected by page duplication: only the first hit matters, and deduplicating
    cannot move it.
    """
    for rank, page in enumerate(retrieved, start=1):
        if page in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: set[int], retrieved: list[int | None], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance.

    The ideal ranking puts every relevant page first, but never more of them than
    there are relevant pages -- capping the ideal at ``min(len(relevant), k)`` is
    what stops a query with one relevant page being scored against an unreachable
    ideal of k relevant results.
    """
    ranking = unique_pages(retrieved)[:k]
    gains = [1.0 if page in relevant else 0.0 for page in ranking]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal_length = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_length + 1))
    return dcg / ideal if ideal else 0.0


# -- corpus setup -----------------------------------------------------------


async def prepare_corpus(
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    qdrant: AsyncQdrantClient,
    redis: Redis,
    encoder: Encoder,
) -> User:
    """Ingest the corpus into a dedicated benchmark organisation.

    A separate org, not the demo tenant: the benchmark reads through the same
    permission-filtered path as a real user, so it needs a user with an org-wide
    grant and a corpus nothing else is writing to.
    """
    from argus.db.enums import PermissionAction, ResourceType, SubjectType
    from argus.db.models.permission import Permission

    async with session_factory() as session:
        org = (
            await session.execute(select(Organization).where(Organization.slug == BENCH_ORG_SLUG))
        ).scalar_one_or_none()
        if org is None:
            org = Organization(name="Retrieval Benchmark", slug=BENCH_ORG_SLUG)
            session.add(org)
            await session.flush()

        user = (
            await session.execute(
                select(User).where(User.org_id == org.id, User.email == "bench@bench.local")
            )
        ).scalar_one_or_none()
        if user is None:
            user = User(
                org_id=org.id,
                email="bench@bench.local",
                full_name="Benchmark Runner",
                # Never used to authenticate: the benchmark calls the retrieval
                # service directly. A placeholder is honest about that.
                password_hash="benchmark-account-cannot-log-in",  # noqa: S106
                role=Role.ADMIN,
            )
            session.add(user)
            await session.flush()

        grant = (
            await session.execute(
                select(Permission).where(
                    Permission.org_id == org.id,
                    Permission.resource_type == ResourceType.ORGANISATION,
                )
            )
        ).scalar_one_or_none()
        if grant is None:
            session.add(
                Permission(
                    org_id=org.id,
                    subject_type=SubjectType.ROLE,
                    subject_role=Role.ADMIN,
                    resource_type=ResourceType.ORGANISATION,
                    action=PermissionAction.MANAGE,
                )
            )
        await session.commit()
        org_id, user_id = org.id, user.id

    for path in sorted(CORPUS.glob("*.pdf")):
        data = path.read_bytes()
        digest = content_hash(data)
        async with session_factory() as session:
            document = (
                await session.execute(
                    select(Document).where(Document.org_id == org_id, Document.sha256 == digest)
                )
            ).scalar_one_or_none()
            if document is not None and document.status is DocumentStatus.INDEXED:
                logger.info("bench_corpus_already_indexed", filename=path.name)
                continue
            if document is None:
                document = Document(
                    org_id=org_id,
                    uploaded_by_user_id=user_id,
                    filename=path.name,
                    mime_type="application/pdf",
                    size_bytes=len(data),
                    sha256=digest,
                    status=DocumentStatus.QUEUED,
                )
                session.add(document)
                await session.flush()
                session.add(DocumentTag(org_id=org_id, document_id=document.id, tag="benchmark"))
                await session.commit()
            document_id = document.id

        async with session_factory() as session:
            pipeline = IngestionPipeline(
                settings=settings,
                session=session,
                qdrant=qdrant,
                redis=redis,
                encoder=encoder,
            )
            report = await pipeline.ingest(document_id, data)
            logger.info(
                "bench_corpus_ingested",
                filename=path.name,
                chunks=report.child_chunks,
                pages=report.page_count,
            )

    async with session_factory() as session:
        found: User = (await session.execute(select(User).where(User.id == user_id))).scalar_one()
        return found


# -- running ----------------------------------------------------------------


def load_dataset() -> list[dict[str, object]]:
    """Read the labelled development queries."""
    if not DATASET.exists():
        raise SystemExit(
            f"Dataset missing: {DATASET}\nRun: .venv/bin/python scripts/build_retrieval_devset.py"
        )
    return [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]


async def run_configuration(
    configuration: Configuration,
    dataset: list[dict[str, object]],
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    qdrant: AsyncQdrantClient,
    redis: Redis,
    encoder: Encoder,
    user_id: int,
    top_k: int,
    pool: int,
) -> ConfigurationResult:
    """Run every query under one configuration."""
    result = ConfigurationResult(name=configuration.name)
    latencies: list[float] = []

    for item in dataset:
        async with session_factory() as session:
            user = (await session.execute(select(User).where(User.id == user_id))).scalar_one()
            service = RetrievalService(
                settings=settings,
                session=session,
                qdrant=qdrant,
                redis=redis,
                encoder=encoder,
            )
            started = time.perf_counter()
            retrieved = await service.retrieve(
                str(item["question"]),
                user=user,
                overrides=configuration.overrides(top_k, pool),
            )
            elapsed = (time.perf_counter() - started) * 1000

        relevant = {int(page) for page in cast("list[int]", item["relevant_pages"])}
        pages = [chunk.page_number for chunk in retrieved.chunks]
        first = next((r for r, p in enumerate(pages, start=1) if p in relevant), None)

        latencies.append(elapsed)
        result.queries.append(
            QueryOutcome(
                query_id=str(item["id"]),
                question=str(item["question"]),
                category=str(item["category"]),
                relevant_pages=sorted(relevant),
                retrieved_pages=pages,
                first_relevant_rank=first,
                latency_ms=round(elapsed, 2),
            )
        )

    outcomes = result.queries
    result.recall_at_k = _mean(
        recall_at_k(set(o.relevant_pages), o.retrieved_pages, top_k) for o in outcomes
    )
    result.precision_at_k = _mean(
        precision_at_k(set(o.relevant_pages), o.retrieved_pages, top_k) for o in outcomes
    )
    result.mrr = _mean(reciprocal_rank(set(o.relevant_pages), o.retrieved_pages) for o in outcomes)
    result.ndcg_at_10 = _mean(
        ndcg_at_k(set(o.relevant_pages), o.retrieved_pages, 10) for o in outcomes
    )
    result.hit_rate = _mean(1.0 if o.first_relevant_rank else 0.0 for o in outcomes)
    result.median_latency_ms = round(statistics.median(latencies), 1) if latencies else 0.0
    result.p95_latency_ms = (
        round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 1) if latencies else 0.0
    )
    return result


def _mean(values: Iterable[float]) -> float:
    collected = list(values)
    return round(sum(collected) / len(collected), 4) if collected else 0.0


def render_table(results: list[ConfigurationResult], top_k: int) -> str:
    """Format the comparison as a fixed-width table."""
    header = (
        f"{'configuration':24} {'Recall@' + str(top_k):>9} {'Prec@' + str(top_k):>8} "
        f"{'MRR':>7} {'nDCG@10':>8} {'hit%':>6} {'p50 ms':>8} {'p95 ms':>8}"
    )
    lines = [header, "-" * len(header)]
    for entry in sorted(results, key=lambda r: -r.ndcg_at_10):
        lines.append(
            f"{entry.name:24} {entry.recall_at_k:9.3f} {entry.precision_at_k:8.3f} "
            f"{entry.mrr:7.3f} {entry.ndcg_at_10:8.3f} {entry.hit_rate * 100:5.0f}% "
            f"{entry.median_latency_ms:8.1f} {entry.p95_latency_ms:8.1f}"
        )
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> None:
    """Prepare the corpus, run every configuration, write the results."""
    settings = get_settings()
    dataset = load_dataset()

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    qdrant = create_qdrant_client(settings)
    from argus.cache.client import create_redis

    redis = create_redis(settings)
    encoder = get_encoder(settings.embeddings, redis)

    try:
        if args.reset:
            async with session_factory() as session:
                org = (
                    await session.execute(
                        select(Organization).where(Organization.slug == BENCH_ORG_SLUG)
                    )
                ).scalar_one_or_none()
                if org is not None:
                    name = collection_name(settings, org.id)
                    if await qdrant.collection_exists(name):
                        await qdrant.delete_collection(name)
                    async for key in redis.scan_iter(match=f"argus:bm25:{org.id}:*"):
                        await redis.delete(key)
                    Bm25Index.clear_memo()

        user = await prepare_corpus(settings, session_factory, qdrant, redis, encoder)

        results = []
        for configuration in CONFIGURATIONS:
            sys.stdout.write(f"running {configuration.name} ...\n")
            sys.stdout.flush()
            results.append(
                await run_configuration(
                    configuration,
                    dataset,
                    settings=settings,
                    session_factory=session_factory,
                    qdrant=qdrant,
                    redis=redis,
                    encoder=encoder,
                    user_id=user.id,
                    top_k=args.top_k,
                    pool=args.pool,
                )
            )
    finally:
        encoder.shutdown()
        await qdrant.close()
        await redis.aclose()
        await engine.dispose()

    table = render_table(results, args.top_k)
    sys.stdout.write("\n" + table + "\n")

    payload = {
        "dataset": DATASET.name,
        "dataset_size": len(dataset),
        "corpus": [p.name for p in sorted(CORPUS.glob("*.pdf"))],
        "top_k": args.top_k,
        "candidate_pool_size": args.pool,
        "embedding_model": settings.embeddings.model_name,
        "reranker_model": settings.retrieval.rerank_model,
        "chunk_size_tokens": settings.retrieval.chunk_size_tokens,
        "chunk_overlap_tokens": settings.retrieval.chunk_overlap_tokens,
        "rrf_k": settings.retrieval.rrf_k,
        "hybrid_alpha": settings.retrieval.hybrid_alpha,
        "note": (
            "Retrieval development set, not the Phase 8 evaluation benchmark. "
            "Relevance is judged at page level so the labels survive re-chunking."
        ),
        "results": [asdict(entry) for entry in results],
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    sys.stdout.write(f"\nwritten: {args.output}\n")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Benchmark retrieval configurations.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--pool", type=int, default=50)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reset", action="store_true", help="Re-ingest the corpus from scratch.")
    args = parser.parse_args()
    configure_logging(level="WARNING", log_format="console")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
