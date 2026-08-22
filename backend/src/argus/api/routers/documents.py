"""Document upload, ingestion progress, chunk inspection and search.

Separate from ``resources.py`` because these routes do something -- move bytes,
enqueue work, run a retrieval pipeline -- rather than read a row. The listing and
detail endpoints for documents stay where the other tenant-scoped reads are.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from argus.api.dependencies import QdrantDep, RedisDep, SettingsDep
from argus.audit.service import record_event
from argus.db.enums import AuditAction, DocumentStatus
from argus.db.models.document import Document, DocumentChunk, DocumentTag
from argus.db.models.user import User
from argus.db.session import SessionDep
from argus.embeddings.encoder import get_encoder
from argus.errors import InvalidRequestError, NotFoundError
from argus.ingestion import storage
from argus.ingestion.parsers import resolve_mime_type
from argus.ingestion.pipeline import content_hash
from argus.ingestion.worker import INGEST_JOB
from argus.logging import get_logger
from argus.permissions.capabilities import Capability
from argus.permissions.dependencies import require_permission
from argus.permissions.scope import resolve_document_access
from argus.retrieval.models import FusionMethod, RetrievalResult
from argus.retrieval.service import RetrievalOverrides, RetrievalService

logger = get_logger(__name__)
router = APIRouter(tags=["documents"])


class DocumentUploaded(BaseModel):
    """Result of an upload."""

    id: int
    filename: str
    mime_type: str
    sha256: str
    size_bytes: int
    status: DocumentStatus
    # False when identical bytes were already present, so the caller can tell
    # "queued for ingestion" from "you already have this".
    created: bool
    queued: bool


class IngestionProgress(BaseModel):
    """Where a document is in the ingestion pipeline."""

    model_config = ConfigDict(from_attributes=True)

    document_id: int
    filename: str
    status: DocumentStatus
    page_count: int | None
    chunk_count: int | None
    indexed_chunks: int
    ingestion_error: str | None
    # Rough, and labelled as such: the stages are not equal in duration, so this
    # is for a progress bar, not for an ETA.
    progress: float


class ChunkOut(BaseModel):
    """One stored chunk, for inspection."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    ordinal: int
    text: str
    token_count: int
    page_number: int | None
    section_heading: str | None
    is_parent: bool
    parent_chunk_id: int | None
    indexed: bool


class SearchRequest(BaseModel):
    """A retrieval request.

    The overrides exist so Phase 8 can drive a configuration sweep through the
    same endpoint a user hits, rather than through a parallel code path that
    might not behave identically.
    """

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    fusion_method: FusionMethod | None = None
    rerank: bool | None = None
    hybrid_alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    hyde: bool | None = None
    multi_query: bool | None = None
    small_to_big: bool | None = None


_STATUS_PROGRESS = {
    DocumentStatus.QUEUED: 0.05,
    DocumentStatus.PARSING: 0.25,
    DocumentStatus.EMBEDDING: 0.65,
    DocumentStatus.INDEXED: 1.0,
    DocumentStatus.FAILED: 1.0,
}


@router.post(
    "/documents",
    response_model=DocumentUploaded,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    redis: RedisDep,
    user: Annotated[User, Depends(require_permission(Capability.DOCUMENTS_WRITE))],
    file: Annotated[UploadFile, File()],
    tags: Annotated[str, Form()] = "",
) -> DocumentUploaded:
    """Store the file and queue it for ingestion.

    Returns 202, not 201: the document exists but is not searchable yet. Parsing
    and embedding happen in the worker, and pretending otherwise would mean
    holding the request open for a minute on a large PDF.
    """
    data = await file.read()
    if not data:
        raise InvalidRequestError("Uploaded file is empty.")
    if len(data) > settings.storage.max_upload_bytes:
        raise InvalidRequestError(
            f"File exceeds the {settings.storage.max_upload_bytes} byte limit.",
            details={"size_bytes": len(data)},
        )

    filename = file.filename or "upload"
    mime_type = resolve_mime_type(filename, file.content_type)
    digest = content_hash(data)

    existing = (
        await session.execute(
            select(Document).where(Document.org_id == user.org_id, Document.sha256 == digest)
        )
    ).scalar_one_or_none()

    if existing is not None:
        # Deduplication. The unique constraint on (org_id, sha256) is what
        # actually enforces this -- two concurrent uploads would both pass this
        # check -- but returning early avoids rewriting the bytes.
        logger.info(
            "document_upload_deduplicated",
            document_id=existing.id,
            org_id=user.org_id,
            sha256=digest[:12],
        )
        return DocumentUploaded(
            id=existing.id,
            filename=existing.filename,
            mime_type=existing.mime_type,
            sha256=existing.sha256,
            size_bytes=existing.size_bytes,
            status=existing.status,
            created=False,
            queued=False,
        )

    storage.write(settings, user.org_id, digest, data)

    document = Document(
        org_id=user.org_id,
        uploaded_by_user_id=user.id,
        filename=filename,
        mime_type=mime_type,
        size_bytes=len(data),
        sha256=digest,
        status=DocumentStatus.QUEUED,
    )
    session.add(document)
    await session.flush()

    for tag in {t.strip() for t in tags.split(",") if t.strip()}:
        session.add(DocumentTag(org_id=user.org_id, document_id=document.id, tag=tag))
    await session.commit()

    queued = await _enqueue(request, document.id, user.org_id)
    return DocumentUploaded(
        id=document.id,
        filename=document.filename,
        mime_type=document.mime_type,
        sha256=document.sha256,
        size_bytes=document.size_bytes,
        status=document.status,
        created=True,
        queued=queued,
    )


async def _enqueue(request: Request, document_id: int, org_id: int) -> bool:
    """Queue the ingestion job, reporting whether it was accepted.

    A failure here leaves the document in ``queued`` rather than raising: the
    upload genuinely succeeded and the bytes are safe, so losing the whole
    request would be the wrong trade. It is logged loudly and the document is
    re-queueable.
    """
    pool = getattr(request.app.state, "arq", None)
    if pool is None:
        logger.warning("ingestion_queue_unavailable", document_id=document_id)
        return False
    try:
        await pool.enqueue_job(INGEST_JOB, document_id, org_id)
    except Exception as exc:  # noqa: BLE001 - arq surfaces connection failures as varied types
        logger.error("ingestion_enqueue_failed", document_id=document_id, error=str(exc))
        return False
    return True


@router.get(
    "/documents/{document_id}/status",
    response_model=IngestionProgress,
    summary="Ingestion progress for one document",
)
async def document_status(
    document_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.DOCUMENTS_READ))],
) -> IngestionProgress:
    """Report where a document is in the pipeline, and why it failed if it did."""
    document = await _authorised_document(session, user, document_id)
    indexed = (
        await session.execute(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                DocumentChunk.document_id == document.id,
                DocumentChunk.is_parent.is_(False),
                DocumentChunk.qdrant_point_id.is_not(None),
            )
        )
    ).scalar_one()

    return IngestionProgress(
        document_id=document.id,
        filename=document.filename,
        status=document.status,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        indexed_chunks=int(indexed),
        ingestion_error=document.ingestion_error,
        progress=_STATUS_PROGRESS.get(document.status, 0.0),
    )


@router.get(
    "/documents/{document_id}/chunks",
    response_model=list[ChunkOut],
    summary="Inspect a document's chunks",
)
async def document_chunks(
    document_id: int,
    session: SessionDep,
    user: Annotated[User, Depends(require_permission(Capability.DOCUMENTS_READ))],
    include_parents: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> list[ChunkOut]:
    """List stored chunks, so chunking can be inspected rather than guessed at."""
    document = await _authorised_document(session, user, document_id)
    statement = select(DocumentChunk).where(DocumentChunk.document_id == document.id)
    if not include_parents:
        statement = statement.where(DocumentChunk.is_parent.is_(False))
    rows = (
        (
            await session.execute(
                statement.order_by(DocumentChunk.ordinal).limit(min(limit, 500)).offset(offset)
            )
        )
        .scalars()
        .all()
    )

    return [
        ChunkOut(
            id=row.id,
            ordinal=row.ordinal,
            text=row.text,
            token_count=row.token_count,
            page_number=row.page_number,
            section_heading=row.section_heading,
            is_parent=row.is_parent,
            parent_chunk_id=row.parent_chunk_id,
            indexed=row.qdrant_point_id is not None,
        )
        for row in rows
    ]


@router.post("/search", response_model=RetrievalResult, summary="Hybrid retrieval")
async def search(
    payload: SearchRequest,
    session: SessionDep,
    settings: SettingsDep,
    qdrant: QdrantDep,
    redis: RedisDep,
    user: Annotated[User, Depends(require_permission(Capability.DOCUMENTS_READ))],
) -> RetrievalResult:
    """Retrieve chunks the caller is permitted to see.

    The access filter is derived from the caller's grants inside the service and
    pushed into Qdrant, so results are restricted before ranking rather than
    after. There is no parameter here through which to widen it.
    """
    service = RetrievalService(
        settings=settings,
        session=session,
        qdrant=qdrant,
        redis=redis,
        encoder=get_encoder(settings.embeddings, redis),
    )
    result = await service.retrieve(
        payload.query,
        user=user,
        overrides=RetrievalOverrides(
            top_k=payload.top_k,
            fusion_method=payload.fusion_method,
            rerank_enabled=payload.rerank,
            hybrid_alpha=payload.hybrid_alpha,
            hyde_enabled=payload.hyde,
            multi_query_enabled=payload.multi_query,
            small_to_big_enabled=payload.small_to_big,
        ),
    )

    # Searching is a read of company documents. It is not a row mutation, so the
    # flush listeners never see it -- exactly the case record_event exists for.
    await record_event(
        session,
        action=AuditAction.READ,
        resource_type="search",
        org_id=user.org_id,
        context={
            "query": payload.query[:500],
            "results": len(result.chunks),
            "fusion": result.fusion_method.value,
            "reranked": result.reranked,
        },
    )
    await session.commit()
    return result


async def _authorised_document(session: SessionDep, user: User, document_id: int) -> Document:
    """Fetch a document the caller is permitted to read, or 404."""
    document = (
        await session.execute(
            select(Document).where(Document.id == document_id, Document.org_id == user.org_id)
        )
    ).scalar_one_or_none()
    if document is None:
        raise NotFoundError("Document not found.")

    scope = await resolve_document_access(session, user)
    tags = set(
        (
            await session.execute(
                select(DocumentTag.tag).where(DocumentTag.document_id == document.id)
            )
        )
        .scalars()
        .all()
    )
    if not scope.allows(document_id=document.id, tags=tags):
        raise NotFoundError("Document not found.")
    return document
