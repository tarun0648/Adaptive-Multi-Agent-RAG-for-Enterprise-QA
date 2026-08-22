"""The ingestion pipeline: bytes in, searchable chunks out.

    parse -> chunk -> persist -> embed -> index -> mark indexed

The document row moves ``queued -> parsing -> embedding -> indexed`` (or
``failed``, with the error preserved) so a user watching an upload sees where it
actually is rather than a spinner.

**Re-ingestion is destructive and deliberate.** Re-processing a document deletes
its existing chunks from MySQL, Qdrant and the BM25 index before writing new
ones. Anything else leaves the corpus holding two generations of the same text,
which inflates every retrieval score for that document and is very hard to notice.

**Deduplication happens by content hash before any of this runs.** Re-uploading
identical bytes returns the existing document rather than doubling the corpus.
The uniqueness is enforced by a database constraint, not just checked here --
two concurrent uploads of the same file would otherwise both pass the check.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointIdsList, PointStruct
from redis.asyncio import Redis
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from argus.config import Settings
from argus.db.enums import DocumentStatus
from argus.db.models.document import Document, DocumentChunk, DocumentTag
from argus.embeddings.encoder import Encoder
from argus.errors import ArgusError
from argus.ingestion.chunking import Chunk, ChunkingResult, chunk_blocks
from argus.ingestion.parsers import parse_document
from argus.ingestion.tokenizer import TokenCounter
from argus.logging import get_logger
from argus.retrieval.bm25 import Bm25Index
from argus.retrieval.filters import (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOCUMENT_ID,
    PAYLOAD_HEADING,
    PAYLOAD_ORG_ID,
    PAYLOAD_PAGE,
    PAYLOAD_TAGS,
)
from argus.vectorstore.collections import ensure_collection

logger = get_logger(__name__)


def content_hash(data: bytes) -> str:
    """SHA-256 of the raw file, used for deduplication."""
    return hashlib.sha256(data).hexdigest()


@dataclass
class IngestionReport:
    """What one ingestion run produced.

    Returned rather than only logged so the worker, the tests and the benchmark
    can all assert on the same numbers, and so Phase 4 can attach them to a span.
    """

    document_id: int
    status: DocumentStatus
    page_count: int | None = None
    parent_chunks: int = 0
    child_chunks: int = 0
    indexed_points: int = 0
    embedding_cache_hits: int = 0
    embedding_cache_misses: int = 0
    hard_splits: int = 0
    warnings: list[str] = field(default_factory=list)
    parse_ms: float = 0.0
    chunk_ms: float = 0.0
    embed_ms: float = 0.0
    index_ms: float = 0.0
    error: str | None = None


class IngestionPipeline:
    """Turns an uploaded file into indexed, retrievable chunks."""

    def __init__(
        self,
        *,
        settings: Settings,
        session: AsyncSession,
        qdrant: AsyncQdrantClient,
        redis: Redis,
        encoder: Encoder,
    ) -> None:
        self.settings = settings
        self.session = session
        self.qdrant = qdrant
        self.redis = redis
        self.encoder = encoder
        self.bm25 = Bm25Index(
            redis,
            k1=settings.retrieval.bm25_k1,
            b=settings.retrieval.bm25_b,
        )

    async def ingest(self, document_id: int, data: bytes) -> IngestionReport:
        """Run the whole pipeline for one document.

        Every failure marks the document ``failed`` with the reason preserved on
        the row, then re-raises. A document stuck in ``parsing`` forever with no
        explanation is the worst possible outcome for whoever uploaded it.
        """
        document = await self._load(document_id)
        report = IngestionReport(document_id=document_id, status=DocumentStatus.PARSING)

        try:
            await self._set_status(document, DocumentStatus.PARSING)

            started = time.perf_counter()
            parsed = parse_document(data, filename=document.filename, mime_type=document.mime_type)
            report.parse_ms = (time.perf_counter() - started) * 1000
            report.page_count = parsed.page_count
            report.warnings.extend(parsed.warnings)

            started = time.perf_counter()
            counter = TokenCounter(self.settings.embeddings.model_name)
            chunked = chunk_blocks(parsed.blocks, settings=self.settings.retrieval, counter=counter)
            report.chunk_ms = (time.perf_counter() - started) * 1000
            report.warnings.extend(chunked.warnings)
            report.hard_splits = chunked.hard_splits

            if not chunked.children:
                await self._fail(document, "document produced no indexable text")
                report.status = DocumentStatus.FAILED
                report.error = "document produced no indexable text"
                return report

            await self._clear_previous(document)
            rows = await self._persist(document, chunked)
            report.parent_chunks = len(chunked.parents)
            report.child_chunks = len(chunked.children)

            await self._set_status(document, DocumentStatus.EMBEDDING)

            children = [(row, chunk) for row, chunk in rows if not chunk.is_parent]
            started = time.perf_counter()
            embeddings = await self.encoder.encode(
                [chunk.embedding_text for _row, chunk in children]
            )
            report.embed_ms = (time.perf_counter() - started) * 1000
            report.embedding_cache_hits = embeddings.cache.hits
            report.embedding_cache_misses = embeddings.cache.misses

            started = time.perf_counter()
            report.indexed_points = await self._index(document, children, embeddings.vectors)
            await self.bm25.add(
                document.org_id,
                [(row.id, chunk.embedding_text) for row, chunk in children],
            )
            report.index_ms = (time.perf_counter() - started) * 1000

            document.page_count = parsed.page_count
            document.chunk_count = len(chunked.children)
            document.ingested_at = datetime.now(UTC)
            document.ingestion_error = "; ".join(report.warnings)[:2000] or None
            await self._set_status(document, DocumentStatus.INDEXED)
            report.status = DocumentStatus.INDEXED

            logger.info(
                "ingestion_complete",
                document_id=document_id,
                org_id=document.org_id,
                child_chunks=report.child_chunks,
                parent_chunks=report.parent_chunks,
                cache_hits=report.embedding_cache_hits,
                warnings=len(report.warnings),
            )
            return report

        except ArgusError as exc:
            await self._fail(document, str(exc))
            report.status = DocumentStatus.FAILED
            report.error = str(exc)
            raise
        except Exception as exc:
            # Anything unexpected still has to leave the row in a truthful state
            # before it propagates.
            await self._fail(document, f"unexpected ingestion failure: {exc}")
            report.status = DocumentStatus.FAILED
            report.error = str(exc)
            raise

    # -- steps -------------------------------------------------------------

    async def _load(self, document_id: int) -> Document:
        document = (
            await self.session.execute(select(Document).where(Document.id == document_id))
        ).scalar_one_or_none()
        if document is None:
            raise ArgusError(f"Document {document_id} no longer exists.")
        return document

    async def _set_status(self, document: Document, status: DocumentStatus) -> None:
        document.status = status
        await self.session.commit()

    async def _fail(self, document: Document, reason: str) -> None:
        # Its own transaction: the failing one is about to be rolled back, and a
        # document left in `parsing` with no error is the worst outcome.
        await self.session.rollback()
        document = await self._load(document.id)
        document.status = DocumentStatus.FAILED
        document.ingestion_error = reason[:2000]
        await self.session.commit()
        logger.warning("ingestion_failed", document_id=document.id, reason=reason)

    async def _clear_previous(self, document: Document) -> None:
        """Remove any chunks from an earlier ingestion of this document."""
        rows = (
            await self.session.execute(
                select(DocumentChunk.id, DocumentChunk.qdrant_point_id).where(
                    DocumentChunk.document_id == document.id
                )
            )
        ).all()
        if not rows:
            return

        chunk_ids = [row[0] for row in rows]
        # Qdrant is keyed by the point id generated at index time, not by the
        # chunk id. Deleting by chunk id silently removes nothing, and every
        # re-ingest would leave a full stale copy of the document searchable --
        # inflating that document's scores and being very hard to notice.
        point_ids = [row[1] for row in rows if row[1] is not None]

        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
        )
        await self.session.commit()
        await self.bm25.remove_document_chunks(document.org_id, chunk_ids)

        if point_ids:
            collection = await ensure_collection(self.qdrant, self.settings, document.org_id)
            await self.qdrant.delete(
                collection_name=collection,
                points_selector=PointIdsList(points=list(point_ids)),
                wait=True,
            )
        logger.info(
            "reingest_cleared_previous_chunks",
            document_id=document.id,
            removed_rows=len(chunk_ids),
            removed_vectors=len(point_ids),
        )

    async def _persist(
        self, document: Document, chunked: ChunkingResult
    ) -> list[tuple[DocumentChunk, Chunk]]:
        """Write chunk rows, resolving parent ordinals to real ids."""
        by_ordinal: dict[int, DocumentChunk] = {}
        pairs: list[tuple[DocumentChunk, Chunk]] = []

        # Parents first: children reference them, so their ids must exist.
        for chunk in [*chunked.parents, *chunked.children]:
            row = DocumentChunk(
                org_id=document.org_id,
                document_id=document.id,
                ordinal=chunk.ordinal,
                text=chunk.text,
                token_count=max(chunk.token_count, 1),
                page_number=chunk.page_number,
                section_heading=chunk.heading,
                is_parent=chunk.is_parent,
            )
            self.session.add(row)
            by_ordinal[chunk.ordinal] = row
            pairs.append((row, chunk))
        await self.session.flush()

        for row, chunk in pairs:
            if chunk.parent_ordinal is not None:
                parent = by_ordinal.get(chunk.parent_ordinal)
                if parent is not None:
                    row.parent_chunk_id = parent.id
        await self.session.commit()
        return pairs

    async def _index(
        self,
        document: Document,
        children: list[tuple[DocumentChunk, Chunk]],
        vectors: list[list[float]],
    ) -> int:
        """Upsert child vectors into the organisation's Qdrant collection."""
        collection = await ensure_collection(self.qdrant, self.settings, document.org_id)
        tags = list(
            (
                await self.session.execute(
                    select(DocumentTag.tag).where(DocumentTag.document_id == document.id)
                )
            )
            .scalars()
            .all()
        )

        points: list[PointStruct] = []
        for (row, _chunk), vector in zip(children, vectors, strict=True):
            point_id = str(uuid.uuid4())
            row.qdrant_point_id = point_id
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        PAYLOAD_ORG_ID: document.org_id,
                        PAYLOAD_DOCUMENT_ID: document.id,
                        PAYLOAD_CHUNK_ID: row.id,
                        PAYLOAD_TAGS: tags,
                        PAYLOAD_PAGE: row.page_number,
                        PAYLOAD_HEADING: row.section_heading,
                    },
                )
            )

        if points:
            await self.qdrant.upsert(collection_name=collection, points=points, wait=True)
        await self.session.commit()
        return len(points)
