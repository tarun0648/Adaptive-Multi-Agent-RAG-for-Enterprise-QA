"""Shared test fixtures.

Two decisions shape this file.

**Tests are hermetic with respect to the environment.** Every ``ARGUS_*``
variable is stripped and ``.env`` loading is disabled before settings are built,
so a developer's local configuration can never change what the suite asserts.
The endpoints below are the only place test infrastructure addresses appear; they
match ``infra/docker-compose.test.yml``.

**Infrastructure is real, not mocked.** MySQL, Redis and Qdrant come from the
ephemeral test stack. Mocking them would test our mocks -- the failure modes that
actually matter (connection pools, transaction semantics, payload filters) only
appear against the real services.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from argus.config import Settings, build_settings
from argus.llm import FakeLLMProvider
from argus.main import create_app

# Matches infra/docker-compose.test.yml. Overridable so CI can map services to
# different host ports without editing this file.
TEST_MYSQL_PORT = int(os.getenv("ARGUS_TEST_MYSQL_PORT", "13306"))
TEST_REDIS_PORT = int(os.getenv("ARGUS_TEST_REDIS_PORT", "16379"))
TEST_QDRANT_PORT = int(os.getenv("ARGUS_TEST_QDRANT_PORT", "16333"))
TEST_QDRANT_GRPC_PORT = int(os.getenv("ARGUS_TEST_QDRANT_GRPC_PORT", "16334"))
TEST_HOST = os.getenv("ARGUS_TEST_HOST", "127.0.0.1")


@pytest.fixture(scope="session", autouse=True)
def _isolate_environment() -> Iterator[None]:
    """Strip inherited ARGUS_* variables for the whole session.

    Without this, a developer with a populated ``.env`` would run the suite
    against their development database -- and the transaction-rollback fixture
    would then be rolling back against real data.
    """
    saved = {key: value for key, value in os.environ.items() if key.startswith("ARGUS_")}
    for key in saved:
        del os.environ[key]
    try:
        yield
    finally:
        os.environ.update(saved)


@pytest.fixture(scope="session")
def settings(_isolate_environment: None) -> Settings:
    """Settings pointed at the ephemeral test stack."""
    return build_settings(
        _env_file=None,
        environment="test",
        database={
            "host": TEST_HOST,
            "port": TEST_MYSQL_PORT,
            "user": "argus_test",
            "password": "argus_test_password",
            "name": "argus_test",
            # A small pool keeps a leaked connection visible as a hang rather
            # than hiding it behind twenty spare sockets.
            "pool_size": 5,
            "max_overflow": 5,
        },
        redis={"host": TEST_HOST, "port": TEST_REDIS_PORT, "db": 0},
        qdrant={
            "host": TEST_HOST,
            "port": TEST_QDRANT_PORT,
            "grpc_port": TEST_QDRANT_GRPC_PORT,
            "collection_prefix": "argus_test",
        },
        llm={"api_key": "test-key-never-used"},
        observability={"log_level": "WARNING", "log_format": "console"},
    )


@pytest.fixture(scope="session")
def app(settings: Settings) -> FastAPI:
    """The application, built but not started."""
    return create_app(settings)


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def running_app(app: FastAPI) -> AsyncIterator[FastAPI]:
    """The application with its lifespan executed.

    httpx's ASGI transport does not run lifespan events, so the engine, Redis
    pool and Qdrant client would be absent from ``app.state``. Driving the
    lifespan context directly avoids taking on ``asgi-lifespan`` as a dependency.
    """
    async with app.router.lifespan_context(app):
        yield app


@pytest_asyncio.fixture(loop_scope="session")
async def client(running_app: FastAPI) -> AsyncIterator[AsyncClient]:
    """HTTP client speaking to the app in-process."""
    transport = ASGITransport(app=running_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        yield http_client


# ---------------------------------------------------------------------------
# MySQL
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def engine(running_app: FastAPI) -> AsyncEngine:
    """The process-wide engine created by the lifespan."""
    engine_obj: AsyncEngine = running_app.state.engine
    return engine_obj


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def harness_table(engine: AsyncEngine) -> AsyncIterator[str]:
    """A scratch table used to prove the rollback fixture actually isolates.

    Temporary until Phase 2 introduces real models and migrations; at that point
    isolation is demonstrated against real tables and this disappears.
    """
    name = "harness_smoke"
    async with engine.begin() as connection:
        await connection.execute(text(f"DROP TABLE IF EXISTS {name}"))
        await connection.execute(
            text(
                f"CREATE TABLE {name} ("
                "  id INT PRIMARY KEY AUTO_INCREMENT,"
                "  label VARCHAR(64) NOT NULL"
                ") ENGINE=InnoDB"
            )
        )
    yield name
    async with engine.begin() as connection:
        await connection.execute(text(f"DROP TABLE IF EXISTS {name}"))


@pytest_asyncio.fixture(loop_scope="session")
async def db_session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A session whose work is always rolled back.

    The connection owns an outer transaction that is never committed; the session
    joins it using SAVEPOINTs, so code under test may call ``commit()`` normally
    and still leave the database untouched. This is faster and far more reliable
    than truncating tables between tests, and it means tests cannot leak state
    into one another even when they fail midway.
    """
    async with engine.connect() as connection:
        transaction = await connection.begin()
        session = AsyncSession(
            bind=connection,
            join_transaction_mode="create_savepoint",
            expire_on_commit=False,
        )
        try:
            yield session
        finally:
            await session.close()
            if transaction.is_active:
                await transaction.rollback()


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(loop_scope="session")
async def redis_client(running_app: FastAPI) -> AsyncIterator[Redis]:
    """Redis client on a database flushed before and after each test."""
    redis: Redis = running_app.state.redis
    await redis.flushdb()
    yield redis
    await redis.flushdb()


# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(loop_scope="session")
async def qdrant_client(running_app: FastAPI) -> AsyncQdrantClient:
    """The process-wide Qdrant client."""
    qdrant: AsyncQdrantClient = running_app.state.qdrant
    return qdrant


@pytest_asyncio.fixture(loop_scope="session")
async def qdrant_collection(
    qdrant_client: AsyncQdrantClient,
    settings: Settings,
) -> AsyncIterator[str]:
    """A uniquely named, empty collection, deleted afterwards.

    Unique per test rather than shared-and-cleared so tests can run concurrently
    later without clobbering each other's vectors.
    """
    name = f"{settings.qdrant.collection_prefix}_{uuid.uuid4().hex[:12]}"
    await qdrant_client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(
            size=settings.embeddings.dimension,
            distance=Distance.COSINE,
        ),
    )
    yield name
    await qdrant_client.delete_collection(collection_name=name)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    """A fresh scripted LLM provider.

    Function-scoped: a queue or call log shared between tests would make failures
    depend on execution order, which is the hardest kind of flake to diagnose.
    """
    return FakeLLMProvider()
