"""FastAPI application factory and process lifespan.

There is no module-level ``app`` object on purpose. Importing this module would
otherwise read the environment and build a settings object as a side effect,
which makes the module unimportable on a machine without configuration and makes
tests order-dependent. Uvicorn is run in factory mode instead:

    uvicorn argus.main:create_app --factory
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arq import create_pool
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from argus.api.exception_handlers import register_exception_handlers
from argus.api.health import router as health_router
from argus.api.middleware import RequestContextMiddleware
from argus.api.routers.auth import router as auth_router
from argus.api.routers.documents import router as documents_router
from argus.api.routers.resources import router as resources_router
from argus.audit.listeners import register_audit_listeners
from argus.cache.client import create_redis
from argus.config import Settings, get_settings
from argus.db.engine import create_engine, create_session_factory
from argus.ingestion.worker import arq_redis_settings
from argus.logging import configure_logging, get_logger
from argus.vectorstore.client import create_qdrant_client

logger = get_logger(__name__)

DESCRIPTION = """
ARGUS - Adaptive Retrieval and Agentic Reasoning for Reliable Enterprise QA.

Phase 1: infrastructure only. Retrieval, agents and evaluation are not yet
implemented, and no evaluation metric exists to report.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the lifetime of every process-wide resource.

    Connection pools are created once here and disposed on shutdown. Creating them
    lazily on first use would race under concurrent startup traffic, and creating
    them at import time would make the module unimportable without a database.
    """
    settings: Settings = app.state.settings

    engine = create_engine(settings)
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    app.state.redis = create_redis(settings)
    app.state.qdrant = create_qdrant_client(settings)

    # Job queue for ingestion. Optional on purpose: if Redis is unreachable the
    # API still serves reads, and uploads are accepted and left queued rather
    # than rejected. Phase 10 asserts that degradation.
    try:
        app.state.arq = await create_pool(arq_redis_settings(settings))
    except Exception as exc:  # noqa: BLE001 - arq surfaces connection failures as varied types
        app.state.arq = None
        logger.warning("job_queue_unavailable", error=str(exc))

    logger.info(
        "startup_complete",
        environment=settings.environment,
        version=settings.app_version,
        database=settings.database.safe_url,
        redis=settings.redis.safe_url,
        qdrant=settings.qdrant.url,
        # Loudly surfaced because a warm cache during a benchmark invalidates
        # every latency and cost number in the run.
        llm_response_cache_enabled=settings.llm.response_cache_enabled,
    )
    if settings.llm.response_cache_enabled:
        logger.warning(
            "llm_response_cache_enabled",
            reason="Cached completions will contaminate latency and cost measurements.",
        )

    try:
        yield
    finally:
        # Dispose in reverse order of creation; each is guarded so one failing
        # shutdown cannot strand the others' sockets.
        if app.state.arq is not None:
            await app.state.arq.aclose()
        for name, closer in (
            ("qdrant", app.state.qdrant.close()),
            ("redis", app.state.redis.aclose()),
            ("mysql", engine.dispose()),
        ):
            try:
                await closer
            except Exception as exc:  # noqa: BLE001 - shutdown must not raise
                logger.warning("shutdown_close_failed", resource=name, error=str(exc))
        logger.info("shutdown_complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application.

    Args:
        settings: Override configuration. Tests pass an explicit object; the
            server passes nothing and the cached environment settings are used.
    """
    settings = settings or get_settings()
    configure_logging(
        level=settings.observability.log_level,
        log_format=settings.observability.log_format,
    )

    app = FastAPI(
        title="ARGUS API",
        description=DESCRIPTION,
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings

    # Middleware is applied outermost-last, so CORS is registered first and the
    # request-context middleware ends up outermost -- every log line emitted while
    # handling the request, including by CORS, carries the request id.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[settings.request_id_header],
    )
    app.add_middleware(RequestContextMiddleware, header_name=settings.request_id_header)

    # Attached to the Session class, so every session in the process is audited
    # -- including ones created by the worker or a script, which never touch this
    # factory. Registering here rather than at import time keeps the side effect
    # in one visible place.
    register_audit_listeners()

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(resources_router)
    app.include_router(documents_router)
    return app
