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
import pathlib
import subprocess
import uuid
from collections.abc import AsyncIterator, Callable, Iterator

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.audit.listeners import register_audit_listeners
from argus.config import Settings, build_settings
from argus.db.enums import Role
from argus.db.models.user import User
from argus.llm import FakeLLMProvider
from argus.main import create_app
from tests.factories import Tenant, build_tenant

# Matches infra/docker-compose.test.yml. Overridable so CI can map services to
# different host ports without editing this file.
TEST_MYSQL_PORT = int(os.getenv("ARGUS_TEST_MYSQL_PORT", "13306"))
TEST_REDIS_PORT = int(os.getenv("ARGUS_TEST_REDIS_PORT", "16379"))
TEST_QDRANT_PORT = int(os.getenv("ARGUS_TEST_QDRANT_PORT", "16333"))
TEST_QDRANT_GRPC_PORT = int(os.getenv("ARGUS_TEST_QDRANT_GRPC_PORT", "16334"))
TEST_HOST = os.getenv("ARGUS_TEST_HOST", "127.0.0.1")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the golden-file regeneration flag."""
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite parser golden files instead of comparing against them.",
    )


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
        auth={
            "jwt_secret": "test-signing-secret-not-used-anywhere-real",
            # argon2 at production cost would add roughly 15ms to every password
            # operation; across the auth and permission suites that is minutes.
            # The tests that care about real cost parameters build their own
            # AuthSettings explicitly.
            "argon2_time_cost": 1,
            "argon2_memory_cost_kib": 8,
            "argon2_parallelism": 1,
            "access_token_ttl_seconds": 900,
        },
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


# ---------------------------------------------------------------------------
# Schema and tenant data
# ---------------------------------------------------------------------------


def _alembic_env(settings: Settings) -> dict[str, str]:
    """Environment for an alembic subprocess pointed at the test database."""
    return {
        **os.environ,
        "ARGUS_ENVIRONMENT": "test",
        "ARGUS_DATABASE__HOST": settings.database.host,
        "ARGUS_DATABASE__PORT": str(settings.database.port),
        "ARGUS_DATABASE__USER": settings.database.user,
        "ARGUS_DATABASE__PASSWORD": settings.database.password.get_secret_value(),
        "ARGUS_DATABASE__NAME": settings.database.name,
        "ARGUS_LLM__API_KEY": "unused",
        "ARGUS_AUTH__JWT_SECRET": "subprocess-secret-long-enough-for-hs256-validation",
    }


def run_alembic(settings: Settings, *args: str) -> subprocess.CompletedProcess[str]:
    """Run an alembic command against the test database and return the result."""
    backend = pathlib.Path(__file__).resolve().parents[1]
    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        [str(backend / ".venv" / "bin" / "alembic"), *args],
        cwd=backend,
        env=_alembic_env(settings),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


@pytest.fixture(scope="session")
def migrated_database(settings: Settings) -> None:
    """Bring the test database to head using the real migrations.

    The suite runs against the migrated schema rather than
    ``Base.metadata.create_all`` so that what is tested is what production will
    actually run -- including the audit_log triggers, which ``create_all`` would
    not install.
    """
    reset = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            str(pathlib.Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"),
            "scripts/db_reset.py",
        ],
        cwd=pathlib.Path(__file__).resolve().parents[1],
        env=_alembic_env(settings),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert reset.returncode == 0, reset.stderr
    result = run_alembic(settings, "upgrade", "head")
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="session")
def demo_password() -> str:
    """Plaintext password shared by every fixture account."""
    return "fixture-password-long-enough"


@pytest.fixture(scope="session")
def demo_password_hash(settings: Settings, demo_password: str) -> str:
    """Hash the fixture password once for the whole session.

    Hashing per test would dominate the suite's runtime for no benefit -- the
    hash is an input to these tests, not the thing under test.
    """
    from argus.auth.passwords import hash_password

    return hash_password(demo_password, settings.auth)


@pytest_asyncio.fixture(loop_scope="session")
async def tenants(
    running_app: FastAPI,
    migrated_database: None,
    demo_password_hash: str,
) -> AsyncIterator[tuple[Tenant, Tenant]]:
    """Two fully populated, disjoint organisations, rebuilt for every test.

    Rebuilt rather than shared because several tests mutate (deactivating a user,
    deleting a conversation), and a shared fixture would make those tests
    order-dependent -- the hardest kind of flake to track down. Truncating and
    re-inserting ~30 rows costs a few milliseconds.
    """
    register_audit_listeners()
    factory: async_sessionmaker[AsyncSession] = running_app.state.session_factory

    async with factory() as session:
        await _truncate_all(session)
        alpha = await build_tenant(session, slug="alpha", password_hash=demo_password_hash)
        beta = await build_tenant(session, slug="beta", password_hash=demo_password_hash)
        await session.commit()
        # Detached copies would lazy-load and raise; re-read what tests address.
        for tenant in (alpha, beta):
            for obj in (
                tenant.org,
                tenant.department,
                tenant.manager_employee,
                tenant.employee,
                tenant.peer_employee,
                tenant.public_document,
                tenant.confidential_document,
                tenant.leave_balance,
                tenant.expense,
                tenant.ticket,
                tenant.conversation,
                tenant.message,
                tenant.second_employee_user,
                *tenant.users.values(),
            ):
                await session.refresh(obj)
        yield alpha, beta


TRUNCATION_ORDER = [
    "audit_log",
    "tickets",
    "expenses",
    "leave_balances",
    "messages",
    "conversations",
    "document_tags",
    "document_chunks",
    "tool_executions",
    "trace_spans",
    "permissions",
    "documents",
    "refresh_tokens",
    "api_keys",
    "employees",
    "departments",
    "users",
    "organizations",
]


async def _truncate_all(session: AsyncSession) -> None:
    await session.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
    for table in TRUNCATION_ORDER:
        await session.execute(text(f"TRUNCATE TABLE `{table}`"))
    await session.execute(text("SET FOREIGN_KEY_CHECKS = 1"))


@pytest.fixture
def alpha(tenants: tuple[Tenant, Tenant]) -> Tenant:
    """The first organisation."""
    return tenants[0]


@pytest.fixture
def beta(tenants: tuple[Tenant, Tenant]) -> Tenant:
    """The second organisation, used as the cross-tenant target."""
    return tenants[1]


@pytest.fixture
def token_for(settings: Settings) -> Callable[[User], str]:
    """Mint an access token directly for a user.

    Permission and isolation tests use this instead of the login endpoint: they
    are about authorization, and paying for a full credential exchange in each
    would only slow them down. The login flow has its own suite.
    """
    from argus.auth.tokens import issue_access_token

    def _mint(user: User) -> str:
        return issue_access_token(
            user_id=user.id,
            org_id=user.org_id,
            role=user.role,
            settings=settings.auth,
        ).token

    return _mint


@pytest.fixture
def headers_for(token_for: Callable[[User], str]) -> Callable[[User], dict[str, str]]:
    """Authorization headers for a user."""

    def _headers(user: User) -> dict[str, str]:
        return {"Authorization": f"Bearer {token_for(user)}"}

    return _headers


ROLE_NAMES = [Role.ADMIN, Role.MANAGER, Role.EMPLOYEE, Role.AUDITOR]


# ---------------------------------------------------------------------------
# Ingestion and retrieval
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def encoder(settings: Settings):
    """One embedding model for the whole session.

    Loading bge-small takes a second or two and several hundred megabytes.
    Per-test would make the retrieval suite unusable; the model is stateless, so
    sharing it is safe.
    """
    from argus.embeddings.encoder import Encoder

    instance = Encoder(settings.embeddings)
    yield instance
    instance.shutdown()


@pytest_asyncio.fixture(loop_scope="session")
async def clean_vector_store(running_app: FastAPI, settings: Settings, tenants):
    """Drop each tenant's Qdrant collection and BM25 index before a test.

    The `tenants` fixture truncates MySQL, but Qdrant and Redis live outside that
    transaction. Without this, chunks from a previous test stay searchable and a
    retrieval assertion can pass or fail depending on what ran before it.
    """
    from argus.retrieval.bm25 import Bm25Index
    from argus.vectorstore.collections import collection_name

    qdrant = running_app.state.qdrant
    redis = running_app.state.redis
    alpha_tenant, beta_tenant = tenants

    for tenant in (alpha_tenant, beta_tenant):
        name = collection_name(settings, tenant.org.id)
        if await qdrant.collection_exists(name):
            await qdrant.delete_collection(name)
    async for key in redis.scan_iter(match="argus:bm25:*"):
        await redis.delete(key)
    Bm25Index.clear_memo()
    yield


@pytest_asyncio.fixture(loop_scope="session")
async def ingest(running_app: FastAPI, settings: Settings, encoder, clean_vector_store):
    """Ingest bytes as a document belonging to a tenant, returning the report."""
    from argus.db.enums import DocumentStatus
    from argus.db.models.document import Document, DocumentTag
    from argus.ingestion.pipeline import IngestionPipeline, content_hash

    factory: async_sessionmaker[AsyncSession] = running_app.state.session_factory

    async def _ingest(
        *,
        org_id: int,
        uploader_id: int,
        data: bytes,
        filename: str,
        mime_type: str,
        tags: list[str] | None = None,
    ):
        async with factory() as session:
            document = Document(
                org_id=org_id,
                uploaded_by_user_id=uploader_id,
                filename=filename,
                mime_type=mime_type,
                size_bytes=len(data),
                sha256=content_hash(data),
                status=DocumentStatus.QUEUED,
            )
            session.add(document)
            await session.flush()
            for tag in tags or []:
                session.add(DocumentTag(org_id=org_id, document_id=document.id, tag=tag))
            await session.commit()
            document_id = document.id

        async with factory() as session:
            pipeline = IngestionPipeline(
                settings=settings,
                session=session,
                qdrant=running_app.state.qdrant,
                redis=running_app.state.redis,
                encoder=encoder,
            )
            return await pipeline.ingest(document_id, data)

    return _ingest


@pytest_asyncio.fixture(loop_scope="session")
async def retriever(running_app: FastAPI, settings: Settings, encoder):
    """Build a RetrievalService bound to a fresh session."""
    from argus.retrieval.service import RetrievalService

    factory: async_sessionmaker[AsyncSession] = running_app.state.session_factory

    async def _search(user, query: str, **overrides):
        from argus.retrieval.service import RetrievalOverrides

        async with factory() as session:
            merged = await session.merge(user)
            service = RetrievalService(
                settings=settings,
                session=session,
                qdrant=running_app.state.qdrant,
                redis=running_app.state.redis,
                encoder=encoder,
                llm=overrides.pop("llm", None),
            )
            return await service.retrieve(
                query, user=merged, overrides=RetrievalOverrides(**overrides)
            )

    return _search
