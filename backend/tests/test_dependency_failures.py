"""Unreachable dependencies produce typed ArgusErrors, not driver exceptions.

Phase 10 builds a chaos suite on this guarantee: if a driver exception can escape
the client wrappers, the API boundary cannot classify it and the caller gets a
500 with a stack trace in it.

Each test points a client at a closed port. That is a real connection failure --
no mocking -- and it is fast because the OS refuses the connection immediately.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import structlog

from argus.cache import client as cache_client
from argus.config import Settings, build_settings
from argus.db import engine as db_engine
from argus.errors import CacheError, DatabaseError, VectorStoreError
from argus.logging import add_correlation_ids, configure_logging, request_id_var, trace_id_var
from argus.main import create_app
from argus.vectorstore import client as vector_client

# Ports in the IANA dynamic range that nothing in this project binds.
DEAD_PORT = 59999


def _unreachable_settings() -> Settings:
    return build_settings(
        _env_file=None,
        environment="test",
        database={
            "host": "127.0.0.1",
            "port": DEAD_PORT,
            "password": "pw",
            "connect_timeout_seconds": 2,
        },
        redis={"host": "127.0.0.1", "port": DEAD_PORT, "socket_connect_timeout_seconds": 1.0},
        qdrant={
            "host": "127.0.0.1",
            "port": DEAD_PORT,
            "timeout_seconds": 2,
            # Off here only: the check runs on a background thread that would warn
            # about an unreachable server, which is the premise of these tests.
            "check_compatibility": False,
        },
        llm={"api_key": "unused"},
        auth={"jwt_secret": "unreachable-settings-secret-long-enough-hs256"},
    )


class TestTypedFailures:
    async def test_mysql_unreachable_raises_database_error(self):
        engine = db_engine.create_engine(_unreachable_settings())
        try:
            with pytest.raises(DatabaseError) as excinfo:
                await db_engine.ping(engine)
            assert excinfo.value.dependency == "mysql"
        finally:
            await engine.dispose()

    async def test_redis_unreachable_raises_cache_error(self):
        redis = cache_client.create_redis(_unreachable_settings())
        try:
            with pytest.raises(CacheError) as excinfo:
                await cache_client.ping(redis)
            assert excinfo.value.dependency == "redis"
        finally:
            await redis.aclose()

    async def test_qdrant_unreachable_raises_vector_store_error(self):
        qdrant = vector_client.create_qdrant_client(_unreachable_settings())
        try:
            with pytest.raises(VectorStoreError) as excinfo:
                await vector_client.ping(qdrant)
            assert excinfo.value.dependency == "qdrant"
        finally:
            await qdrant.close()

    @pytest.mark.parametrize(
        ("error_type", "expected"),
        [(DatabaseError, False), (CacheError, False), (VectorStoreError, False)],
    )
    def test_dependency_failures_never_expose_their_message(self, error_type, expected):
        assert error_type.expose_message is expected


class TestLifespanShutdown:
    async def test_shutdown_survives_a_failing_close(self, monkeypatch):
        # A dependency that errors on close must not strand the others' sockets:
        # the process would then leak connections on every restart.
        app = create_app(_unreachable_settings())
        closed: list[str] = []

        async with app.router.lifespan_context(app):

            async def _explode() -> None:
                raise RuntimeError("close failed")

            async def _record_aclose() -> None:
                closed.append("redis")

            monkeypatch.setattr(app.state.qdrant, "close", _explode)
            monkeypatch.setattr(app.state.redis, "aclose", _record_aclose)

        # Qdrant blew up first; Redis was still closed afterwards.
        assert closed == ["redis"]


class TestLoggingCorrelation:
    """The correlation processor is a pure function, so it is tested as one.

    structlog's ``capture_logs`` helper replaces the entire processor chain, which
    means it cannot observe our processor at all -- so the chain is verified
    end-to-end through real stdout instead.
    """

    def test_trace_id_is_attached_when_set(self):
        token = trace_id_var.set("trace-abc")
        try:
            assert add_correlation_ids(None, "info", {"event": "x"})["trace_id"] == "trace-abc"
        finally:
            trace_id_var.reset(token)

    def test_request_id_is_attached_when_set(self):
        token = request_id_var.set("req-42")
        try:
            assert add_correlation_ids(None, "info", {"event": "x"})["request_id"] == "req-42"
        finally:
            request_id_var.reset(token)

    def test_no_correlation_keys_when_unset(self):
        assert add_correlation_ids(None, "info", {"event": "x"}) == {"event": "x"}

    def test_an_explicit_value_wins_over_the_context(self):
        # A caller binding its own request_id (a background job replaying a
        # request, say) must not have it overwritten by ambient context.
        token = request_id_var.set("ambient")
        try:
            event = add_correlation_ids(None, "info", {"event": "x", "request_id": "explicit"})
            assert event["request_id"] == "explicit"
        finally:
            request_id_var.reset(token)

    def test_configured_chain_emits_json_with_the_request_id(self, capsys):
        configure_logging(level="INFO", log_format="json")
        token = request_id_var.set("req-end-to-end")
        try:
            structlog.get_logger("argus.test").info("emitted", extra_field=7)
        finally:
            request_id_var.reset(token)
        line = capsys.readouterr().out.strip().splitlines()[-1]
        payload = json.loads(line)
        assert payload["request_id"] == "req-end-to-end"
        assert payload["event"] == "emitted"
        assert payload["extra_field"] == 7
        assert payload["level"] == "info"


class TestNonHttpScopes:
    async def test_middleware_passes_through_non_http_scopes(self):
        # Lifespan and websocket scopes have no headers; touching them would
        # crash startup rather than a request.
        from argus.api.middleware import RequestContextMiddleware

        seen: list[str] = []

        async def inner_app(scope, receive, send):
            seen.append(scope["type"])

        middleware = RequestContextMiddleware(inner_app)
        await middleware({"type": "lifespan"}, asyncio.Queue().get, lambda _m: asyncio.sleep(0))
        assert seen == ["lifespan"]
