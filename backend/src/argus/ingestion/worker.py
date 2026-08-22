"""The arq worker that runs ingestion.

A separate process from the API, by design. Ingestion is CPU-bound (parsing,
tokenising, a torch forward pass per batch) and holds the GIL for long stretches;
running it in the API process would stall every request in flight. Scaling the
two independently also means a burst of uploads does not degrade chat latency.

Resources are built once in ``startup`` and reused across jobs. Loading the
embedding model per job would dominate the runtime of every small document.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from arq.connections import RedisSettings as ArqRedisSettings

from argus.audit.listeners import register_audit_listeners
from argus.cache.client import create_redis
from argus.config import Settings, get_settings
from argus.db.engine import create_engine, create_session_factory
from argus.embeddings.encoder import get_encoder
from argus.ingestion import storage
from argus.ingestion.pipeline import IngestionPipeline, IngestionReport
from argus.logging import configure_logging, get_logger
from argus.vectorstore.client import create_qdrant_client

if TYPE_CHECKING:
    from arq.typing import WorkerSettingsType

logger = get_logger(__name__)

INGEST_JOB = "ingest_document"


async def ingest_document(ctx: dict[str, Any], document_id: int, org_id: int) -> dict[str, Any]:
    """Ingest one document. Enqueued by the upload endpoint.

    Takes ids rather than bytes: arq serialises job arguments into Redis, and
    putting a 50MB PDF through the queue would be both slow and a good way to
    exhaust Redis memory. The bytes are read from shared storage instead.
    """
    settings: Settings = ctx["settings"]
    session_factory = ctx["session_factory"]

    async with session_factory() as session:
        from sqlalchemy import select

        from argus.db.models.document import Document

        document = (
            await session.execute(select(Document).where(Document.id == document_id))
        ).scalar_one_or_none()
        if document is None or document.org_id != org_id:
            logger.warning("ingest_job_document_missing", document_id=document_id)
            return {"status": "missing", "document_id": document_id}

        data = storage.read(settings, org_id, document.sha256)
        pipeline = IngestionPipeline(
            settings=settings,
            session=session,
            qdrant=ctx["qdrant"],
            redis=ctx["redis"],
            encoder=ctx["encoder"],
        )
        report: IngestionReport = await pipeline.ingest(document_id, data)

    return {
        "status": report.status.value,
        "document_id": report.document_id,
        "child_chunks": report.child_chunks,
        "parent_chunks": report.parent_chunks,
        "cache_hits": report.embedding_cache_hits,
        "warnings": report.warnings,
    }


async def startup(ctx: dict[str, Any]) -> None:
    """Build the resources every job shares."""
    settings = get_settings()
    configure_logging(
        level=settings.observability.log_level,
        log_format=settings.observability.log_format,
    )
    register_audit_listeners()

    engine = create_engine(settings)
    ctx["settings"] = settings
    ctx["engine"] = engine
    ctx["session_factory"] = create_session_factory(engine)
    ctx["redis"] = create_redis(settings)
    ctx["qdrant"] = create_qdrant_client(settings)
    ctx["encoder"] = get_encoder(settings.embeddings, ctx["redis"])
    # Load the model now rather than inside the first job, so a misconfigured
    # model fails at worker startup instead of failing one upload silently.
    ctx["encoder"].dimension()
    logger.info("worker_started", queue=settings.worker.queue_name)


async def shutdown(ctx: dict[str, Any]) -> None:
    """Release everything startup built."""
    encoder = ctx.get("encoder")
    if encoder is not None:
        encoder.shutdown()
    qdrant = ctx.get("qdrant")
    if qdrant is not None:
        await qdrant.close()
    redis = ctx.get("redis")
    if redis is not None:
        await redis.aclose()
    engine = ctx.get("engine")
    if engine is not None:
        await engine.dispose()
    logger.info("worker_stopped")


def arq_redis_settings(settings: Settings) -> ArqRedisSettings:
    """Build arq's Redis connection settings from ARGUS config."""
    return ArqRedisSettings(
        host=settings.redis.host,
        port=settings.redis.port,
        database=settings.redis.db,
        password=(settings.redis.password.get_secret_value() if settings.redis.password else None),
    )


class WorkerSettings:
    """Job definitions and lifecycle hooks for the arq worker.

    Deliberately holds only what is safe to evaluate at import time. Connection
    settings are supplied by :func:`run` instead -- see the note there.
    """

    functions: ClassVar[list[Any]] = [ingest_document]
    on_startup = startup
    on_shutdown = shutdown


def run() -> None:
    """Start the worker. Entry point for ``python -m argus.ingestion.worker``.

    Configuration is passed explicitly rather than left on the settings class,
    which is not a stylistic preference: ``arq``'s CLI reads
    ``settings_cls.__dict__`` -- class attributes only, evaluated at import time.
    An ``__init__`` that sets them never runs, so anything configured there is
    silently dropped and the worker falls back to ``localhost``. In Docker that
    means it starts, looks healthy, and cannot reach Redis.

    Reading configuration at class-definition time instead would fix that and
    break importing this module without a full environment -- which the API does,
    to enqueue jobs. Building the worker here avoids both.
    """
    from arq.worker import run_worker

    settings = get_settings()
    # arq types its settings argument against a base class whose attribute
    # annotations conflict with plain callables; the cast keeps the call honest
    # without contorting the class to satisfy a stub.
    run_worker(
        cast("WorkerSettingsType", WorkerSettings),
        redis_settings=arq_redis_settings(settings),
        max_jobs=settings.worker.max_jobs,
        job_timeout=settings.worker.job_timeout_seconds,
        keep_result=settings.worker.keep_result_seconds,
        health_check_interval=settings.worker.health_check_interval_seconds,
        max_tries=settings.worker.max_tries,
    )


if __name__ == "__main__":
    run()
