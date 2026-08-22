"""Async SQLAlchemy engine and session factory.

Nothing in the request path may block the event loop, so the engine is the
asyncio variant driving ``asyncmy``. The engine is created once per process at
startup (see the lifespan in :mod:`argus.main`) rather than per request: a
connection pool that is rebuilt per request is not a pool.
"""

from __future__ import annotations

import time

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from argus.config import Settings
from argus.errors import DatabaseError


def create_engine(settings: Settings) -> AsyncEngine:
    """Build the process-wide async engine from settings."""
    db = settings.database
    return create_async_engine(
        db.url,
        echo=db.echo,
        pool_size=db.pool_size,
        max_overflow=db.max_overflow,
        pool_timeout=db.pool_timeout_seconds,
        pool_recycle=db.pool_recycle_seconds,
        # Costs one round trip per checkout but turns "stale connection" -- the
        # most common production MySQL failure -- into a transparent reconnect.
        pool_pre_ping=db.pool_pre_ping,
        connect_args={"connect_timeout": db.connect_timeout_seconds},
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Build the session factory bound to ``engine``.

    ``expire_on_commit`` is off because expiring attributes after commit forces a
    lazy reload on next access, and a lazy reload inside an async context is an
    ``asyncio`` error waiting to happen (SQLAlchemy raises ``MissingGreenlet``).
    """
    return async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


async def ping(engine: AsyncEngine) -> float:
    """Round-trip a trivial query and return the latency in milliseconds.

    Raises:
        DatabaseError: if the database is unreachable or rejects the query.
    """
    started = time.perf_counter()
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise DatabaseError(f"MySQL health check failed: {exc}") from exc
    except OSError as exc:  # socket-level failures never reach SQLAlchemyError
        raise DatabaseError(f"MySQL unreachable: {exc}") from exc
    return (time.perf_counter() - started) * 1000
