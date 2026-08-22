"""Liveness and readiness endpoints.

The split matters operationally. ``/health`` answers "is this process alive?" and
touches nothing, so an orchestrator will not kill a healthy container because
MySQL blipped. ``/health/ready`` answers "should traffic be routed here?" and
probes every dependency, so a container that cannot serve is pulled from the load
balancer instead of returning errors to users.

Note: readiness output names dependencies and reports their errors. That is
useful to an operator and mildly useful to an attacker, so Phase 11's nginx
config keeps ``/health/ready`` off the public listener.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, Field

from argus.api.dependencies import EngineDep, QdrantDep, RedisDep, SettingsDep
from argus.cache import client as cache_client
from argus.db import engine as db_engine
from argus.errors import ArgusError
from argus.logging import get_logger
from argus.vectorstore import client as vector_client

logger = get_logger(__name__)
router = APIRouter(tags=["health"])

_ERROR_MAX_CHARS = 200


class LivenessResponse(BaseModel):
    """Process is up. No dependency was contacted to produce this."""

    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str


class DependencyHealth(BaseModel):
    """Result of probing one backing service."""

    name: str
    status: Literal["ok", "error"]
    latency_ms: float = Field(ge=0.0)
    target: str
    error: str | None = None


class ReadinessResponse(BaseModel):
    """Aggregate readiness across every backing service."""

    status: Literal["ok", "error"]
    checked_at: datetime
    dependencies: list[DependencyHealth]


@router.get("/health", response_model=LivenessResponse, summary="Liveness probe")
async def liveness(settings: SettingsDep) -> LivenessResponse:
    """Report that the process is running. Never touches a dependency."""
    return LivenessResponse(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )


async def _probe(
    name: str,
    target: str,
    probe: Coroutine[Any, Any, float],
    timeout_seconds: float,
) -> DependencyHealth:
    """Run one dependency probe under a deadline and never raise."""
    started = asyncio.get_running_loop().time()
    try:
        latency_ms = await asyncio.wait_for(probe, timeout=timeout_seconds)
    except TimeoutError:
        elapsed_ms = (asyncio.get_running_loop().time() - started) * 1000
        return DependencyHealth(
            name=name,
            status="error",
            latency_ms=round(elapsed_ms, 2),
            target=target,
            error=f"probe exceeded {timeout_seconds}s deadline",
        )
    except ArgusError as exc:
        elapsed_ms = (asyncio.get_running_loop().time() - started) * 1000
        return DependencyHealth(
            name=name,
            status="error",
            latency_ms=round(elapsed_ms, 2),
            target=target,
            error=str(exc)[:_ERROR_MAX_CHARS],
        )
    return DependencyHealth(
        name=name,
        status="ok",
        latency_ms=round(latency_ms, 2),
        target=target,
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    responses={
        status.HTTP_200_OK: {"description": "Every dependency is reachable"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "At least one dependency failed"},
    },
)
async def readiness(
    response: Response,
    settings: SettingsDep,
    engine: EngineDep,
    redis: RedisDep,
    qdrant: QdrantDep,
) -> ReadinessResponse:
    """Probe MySQL, Redis and Qdrant concurrently and report each one.

    Concurrently, not sequentially: three 5-second timeouts in series would let a
    readiness probe take 15 seconds, which is longer than most orchestrators wait
    before declaring the container dead.
    """
    timeout = settings.observability.health_check_timeout_seconds
    dependencies = await asyncio.gather(
        _probe("mysql", settings.database.safe_url, db_engine.ping(engine), timeout),
        _probe("redis", settings.redis.safe_url, cache_client.ping(redis), timeout),
        _probe("qdrant", settings.qdrant.url, vector_client.ping(qdrant), timeout),
    )

    failed = [dependency.name for dependency in dependencies if dependency.status == "error"]
    if failed:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        logger.warning("readiness_failed", failed_dependencies=failed)

    return ReadinessResponse(
        status="error" if failed else "ok",
        checked_at=datetime.now(UTC),
        dependencies=list(dependencies),
    )
