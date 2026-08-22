"""Liveness and readiness endpoints."""

from __future__ import annotations

import asyncio

import pytest

from argus.db import engine as db_engine
from argus.errors import DatabaseError


class TestLiveness:
    async def test_returns_ok_without_touching_dependencies(self, client, monkeypatch):
        # If liveness probed MySQL, a database blip would make an orchestrator
        # kill a perfectly healthy container.
        async def _explode(*_args, **_kwargs):
            raise AssertionError("liveness must not touch the database")

        monkeypatch.setattr(db_engine, "ping", _explode)
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    async def test_reports_service_metadata(self, client):
        body = (await client.get("/health")).json()
        assert body["service"] == "argus"
        assert body["environment"] == "test"
        assert body["version"]


@pytest.mark.integration
class TestReadiness:
    async def test_all_dependencies_green(self, client):
        response = await client.get("/health/ready")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        names = {dependency["name"] for dependency in body["dependencies"]}
        assert names == {"mysql", "redis", "qdrant"}
        assert all(dependency["status"] == "ok" for dependency in body["dependencies"])

    async def test_every_dependency_reports_a_latency(self, client):
        body = (await client.get("/health/ready")).json()
        for dependency in body["dependencies"]:
            assert dependency["latency_ms"] > 0

    async def test_targets_never_contain_the_password(self, client):
        body = (await client.get("/health/ready")).json()
        for dependency in body["dependencies"]:
            assert "argus_test_password" not in dependency["target"]

    async def test_returns_503_when_a_dependency_fails(self, client, monkeypatch):
        async def _fail(*_args, **_kwargs):
            raise DatabaseError("connection refused")

        monkeypatch.setattr(db_engine, "ping", _fail)
        response = await client.get("/health/ready")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "error"
        failed = next(d for d in body["dependencies"] if d["name"] == "mysql")
        assert failed["status"] == "error"

    async def test_one_failure_does_not_hide_the_healthy_ones(self, client, monkeypatch):
        async def _fail(*_args, **_kwargs):
            raise DatabaseError("connection refused")

        monkeypatch.setattr(db_engine, "ping", _fail)
        body = (await client.get("/health/ready")).json()
        healthy = [d["name"] for d in body["dependencies"] if d["status"] == "ok"]
        assert set(healthy) == {"redis", "qdrant"}

    async def test_a_hanging_dependency_times_out_rather_than_hanging(
        self, client, settings, monkeypatch
    ):
        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(30)
            return 0.0

        monkeypatch.setattr(db_engine, "ping", _hang)
        monkeypatch.setattr(settings.observability, "health_check_timeout_seconds", 0.2)
        response = await client.get("/health/ready")
        assert response.status_code == 503
        failed = next(d for d in response.json()["dependencies"] if d["name"] == "mysql")
        assert "deadline" in failed["error"]

    async def test_probes_run_concurrently(self, client, monkeypatch):
        # Sequential probes would make a readiness check take the sum of the
        # timeouts, which is longer than an orchestrator will wait.
        async def _slow(*_args, **_kwargs):
            await asyncio.sleep(0.3)
            return 300.0

        monkeypatch.setattr(db_engine, "ping", _slow)
        started = asyncio.get_running_loop().time()
        await client.get("/health/ready")
        elapsed = asyncio.get_running_loop().time() - started
        assert elapsed < 0.9
